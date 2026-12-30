#!/usr/bin/env python3
"""Bounded, reproducible plain PyTorch/PEFT LoRA training and export."""
from __future__ import annotations
import argparse, copy, hashlib, json, math, random, re, shutil, sys, time
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
BASE='Qwen/Qwen3.5-4B'
REV='851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'
BROAD=('q_proj','k_proj','v_proj','o_proj','in_proj_qkv','in_proj_z','in_proj_b','in_proj_a','out_proj','gate_proj','up_proj','down_proj')
QV=('q_proj','v_proj')
FORMAT_TARGET_TYPES=('assistant_header','tool_header','assistant_text','tool_body','assistant_separator','assistant_end')
RESERVED=re.compile(r'<\|(?:im_start|im_end|im_sep|assistant|user|system|python|read|write|tool_call|fim_suffix|ghissue|g\w+)\|>')


def _deps():
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, PeftModel, get_peft_model
    except ImportError as e: raise RuntimeError(f'training/export dependencies unavailable: {e}') from e
    return torch,AutoModelForCausalLM,AutoTokenizer,LoraConfig,PeftModel,get_peft_model


def encode_conversation(row,tokenizer):
    """Render the unchanged template and supervise assistant spans only."""
    source=row.get('messages')
    if not isinstance(source,list) or not source: raise ValueError('messages must be a nonempty list')
    msgs=copy.deepcopy(source)
    for m in msgs:
        if not isinstance(m,dict) or m.get('role') not in ('system','user','assistant','tool'): raise ValueError('invalid message')
        if isinstance(m.get('content'),str) and RESERVED.search(m['content']): raise ValueError('reserved control token in source content')
        for call in m.get('tool_calls') or []:
            args=call.get('function',{}).get('arguments')
            if isinstance(args,str):
                try: call['function']['arguments']=json.loads(args)
                except (ValueError,TypeError) as e: raise ValueError('tool-call arguments are not valid JSON') from e
    template_args={'add_generation_prompt':False}
    if row.get('tools'):
        template_args['tools']=row['tools']
    rendered=tokenizer.apply_chat_template(msgs,tokenize=False,**template_args)
    ids_out=tokenizer.apply_chat_template(msgs,tokenize=True,**template_args)
    if isinstance(ids_out,dict): ids_out=ids_out['input_ids']
    if ids_out and isinstance(ids_out[0],list): ids_out=ids_out[0]
    enc=tokenizer(rendered,add_special_tokens=False,return_offsets_mapping=True)
    ids=list(enc['input_ids']); offsets=enc['offset_mapping']
    if ids!=list(ids_out): raise ValueError('template tokenization mismatch')
    if len(ids)>8192: raise ValueError('serialized conversation exceeds 8192 tokens')
    labels=[-100]*len(ids)
    target_kinds=[None]*len(ids)
    pattern=r'<\|im_start\|>assistant(?:(?!<\|im_sep\|>).)*<\|im_sep\|>(.*?)<\|im_end\|>'
    assistant_messages=list(re.finditer(pattern,rendered,re.S))
    for match in assistant_messages:
        body_start,b=match.span(1)
        header_start=match.start()+len('<|im_start|>assistant')
        header_end=body_start-len('<|im_sep|>')
        routed='to=' in rendered[header_start:header_end]
        header_kind='tool_header' if routed else 'assistant_header'
        body_kind='tool_body' if routed else 'assistant_text'
        a=body_start; body=match.group(1)
        empty=re.match(r'(?:<think>|<\|think\|>)\s*(?:</think>|<\|/think\|>)\s*',body)
        if empty: a+=empty.end()
        for i,(lo,hi) in enumerate(offsets):
            if hi>lo and header_start<=lo and hi<=header_end:
                labels[i]=ids[i];target_kinds[i]=header_kind
            elif hi>lo and a<=lo and hi<=b:
                labels[i]=ids[i];target_kinds[i]=body_kind
    sep_id=tokenizer.convert_tokens_to_ids('<|im_sep|>')
    sep_tokens=[i for i,value in enumerate(ids) if value==sep_id]
    sep_spans=list(re.finditer(r'<\|im_sep\|>',rendered))
    if len(sep_tokens)!=len(sep_spans): raise ValueError('template separator-token IDs are inconsistent')
    assistant_seps={match.start(1)-len('<|im_sep|>') for match in assistant_messages}
    for span,index in zip(sep_spans,sep_tokens):
        if span.start() in assistant_seps:
            labels[index]=sep_id;target_kinds[index]='assistant_separator'
    end_id=tokenizer.convert_tokens_to_ids('<|im_end|>')
    end_tokens=[i for i,value in enumerate(ids) if value==end_id]
    end_spans=list(re.finditer(r'<\|im_end\|>',rendered))
    if len(end_tokens)!=len(end_spans): raise ValueError('template end-token IDs are inconsistent')
    assistant_ends={m.end()-len('<|im_end|>') for m in assistant_messages}
    for span,index in zip(end_spans,end_tokens):
        if span.start() in assistant_ends:
            labels[index]=end_id;target_kinds[index]='assistant_end'
    targets=sum(x!=-100 for x in labels)
    if not targets: raise ValueError('conversation has no assistant targets')
    if targets>6144: raise ValueError('assistant output exceeds 6144 tokens')
    return {'input_ids':ids,'labels':labels,'offset_mapping':offsets,'target_kinds':target_kinds,'track':row.get('track'),'lang':row.get('lang'),'problem_id':row.get('problem_id')}


def target_modules(model,coverage):
    import torch.nn as nn
    suffixes=BROAD if coverage=='broad' else QV
    found=[name for name,module in model.named_modules() if isinstance(module,nn.Linear) and '.layers.' in name and name.rsplit('.',1)[-1] in suffixes]
    expected=248 if coverage=='broad' else 16
    if len(found)!=expected: raise RuntimeError(f'{coverage} target mismatch: expected {expected} decoder Linear modules, found {len(found)}')
    return found


def seed_all(torch,seed=2601):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def load_base(torch,AutoModelForCausalLM):
    return AutoModelForCausalLM.from_pretrained(BASE,revision=REV,token=False,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True)


def _read_rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def _validation_nll(model,rows,torch,device):
    sums={}; counts={}; conversations={}; format_sums={}; format_counts={}
    model.eval()
    with torch.inference_mode():
        for row in rows:
            ids=torch.tensor([row['input_ids']],device=device)
            labels=torch.tensor([row['labels']],device=device)
            logits=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).logits[:,:-1,:].float()
            target=labels[:,1:]
            mask=target!=-100
            losses=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),target.reshape(-1),ignore_index=-100,reduction='none').reshape(target.shape)
            key=f\"{row['track']}/{row['lang']}\"
            sums[key]=sums.get(key,0.0)+float(losses[mask].sum())
            counts[key]=counts.get(key,0)+int(mask.sum())
            conversations[key]=conversations.get(key,0)+1
            kinds=row['target_kinds'][1:]
            for kind in FORMAT_TARGET_TYPES:
                kind_count=kinds.count(kind)
                if kind_count:
                    kind_mask=torch.tensor([value==kind for value in kinds],device=device).unsqueeze(0)&mask
                    format_sums[kind]=format_sums.get(kind,0.0)+float(losses[kind_mask].sum())
                    format_counts[kind]=format_counts.get(kind,0)+kind_count
    by_track_language={key:{'nll':sums[key]/counts[key],'tokens':counts[key],'conversations':conversations[key]} for key in sorted(sums)}
    by_format_token={kind:{'nll':format_sums[kind]/format_counts[kind],'tokens':format_counts[kind]} for kind in sorted(format_sums)}
    return by_track_language,by_format_token


def _lora_activation_probe(model,rows,torch,device,top_k=20):
    totals={}; handles=[]; active_masks={}; token_counts={kind:0 for kind in FORMAT_TARGET_TYPES}
    for name,module in model.named_modules():
        branches=getattr(module,'lora_B',None)
        scales=getattr(module,'scaling',{})
        if branches is None or 'default' not in branches: continue
        scale=float(scales.get('default',1.0))
        def capture(_layer,_inputs,output,name=name,scale=scale):
            values=output[0,:-1].float().norm(dim=-1)*scale
            by_kind=torch.stack([values[active_masks[kind]].sum() for kind in FORMAT_TARGET_TYPES])
            totals[name]=totals[name]+by_kind if name in totals else by_kind
        handles.append(branches['default'].register_forward_hook(capture))
    if not handles: raise RuntimeError('no active LoRA output branches found for activation probe')
    model.eval()
    try:
        with torch.inference_mode():
            for row in rows:
                ids=torch.tensor([row['input_ids']],device=device)
                shifted=row['target_kinds'][1:]
                active_masks={kind:torch.tensor([value==kind for value in shifted],device=device) for kind in FORMAT_TARGET_TYPES}
                for kind,mask in active_masks.items(): token_counts[kind]+=int(mask.sum())
                model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False)
    finally:
        for handle in handles: handle.remove()
    if not totals: raise RuntimeError('activation probe observed no LoRA outputs')
    report={}
    for index,kind in enumerate(FORMAT_TARGET_TYPES):
        if token_counts[kind]:
            ranked=sorted(((name,float(values[index].cpu())/token_counts[kind]) for name,values in totals.items()),key=lambda item:item[1],reverse=True)
            report[kind]={'tokens':token_counts[kind],'top_modules':[{'module':name,'mean_scaled_lora_output_norm':value} for name,value in ranked[:top_k]]}
        else: report[kind]={'tokens':0,'top_modules':[]}
    report['modules_observed']=len(totals)
    report['probes']=[{'problem_id':row.get('problem_id'),'track':row['track'],'lang':row['lang']} for row in rows]
    report['interpretation']='Teacher-forced scaled LoRA output norms grouped by gold next-token class; descriptive only, not causal.'
    return report


def _ordered_rows(rows,seed):
    buckets={k:[] for k in ('code','math','agent')}
    for row in rows: buckets[row['track']].append(row)
    rng=random.Random(seed)
    for values in buckets.values(): rng.shuffle(values)
    ordered=[]
    while any(buckets.values()):
        for track,count in (('code',6),('math',6),('agent',4)):
            if len(buckets[track])<count: raise ValueError(f'data does not support complete 6/6/4 updates: {track}')
            ordered.extend(buckets[track][:count]); del buckets[track][:count]
    return ordered


def train(args):
    torch,AutoModelForCausalLM,AutoTokenizer,LoraConfig,_,get_peft_model=_deps()
    if not torch.cuda.is_available(): raise RuntimeError('GPU training/preflight requires CUDA in Marimo')
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    preflight=bool(getattr(args,'preflight',False)); steps=16 if preflight else args.max_steps
    if not preflight and steps not in (128,256): raise ValueError('max-steps must be 128 or 256')
    train_path=args.data/'train.jsonl'
    rows=_ordered_rows(_read_rows(train_path),2601)[:steps*16]
    if len(rows)!=steps*16: raise ValueError('insufficient rows for requested update count')
    if any(not row.get('problem_id') or row.get('lang') not in ('en','vi') for row in rows): raise ValueError('training rows require problem_id and en/vi lang')
    train_sha256=hashlib.sha256(train_path.read_bytes()).hexdigest()
    ordered_pairs=[(row['problem_id'],row['lang']) for row in rows]
    ordered_sha256=hashlib.sha256(json.dumps(ordered_pairs,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    update_order=[{'update':index//16+1,'slot':index%16,'problem_id':row['problem_id'],'lang':row['lang'],'track':row['track']} for index,row in enumerate(rows)]
    update_order_sha256=hashlib.sha256(json.dumps(update_order,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    tokenizer=AutoTokenizer.from_pretrained(BASE,revision=REV,token=False)
    encoded=[encode_conversation(row,tokenizer) for row in rows]
    validation=[encode_conversation(row,tokenizer) for row in _read_rows(args.data/'validation.jsonl')]
    token_counts={t:sum(sum(x!=-100 for x in row['labels']) for row in encoded if row['track']==t) for t in ('code','math','agent')}
    token_counts_by_track_language={f'{t}/{lang}':sum(sum(x!=-100 for x in row['labels']) for row in encoded if row['track']==t and row['lang']==lang) for t in ('code','math','agent') for lang in ('en','vi')}
    provenance={'coverage':args.coverage,'seed':2601,'train_jsonl_sha256':train_sha256,'selected_rows':len(rows),'ordered_problem_lang_sha256':ordered_sha256,'update_order_sha256':update_order_sha256,'conversations_per_update':16,'microbatch':1,'gradient_accumulation':16,'track_mix_per_update':{'code':6,'math':6,'agent':4}}
    seed_all(torch); model=load_base(torch,AutoModelForCausalLM); targets=target_modules(model,args.coverage)
    cfg=LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,bias='none',task_type='CAUSAL_LM',target_modules=targets,use_rslora=False,use_dora=False)
    model=get_peft_model(model,cfg); model.config.use_cache=False; model.gradient_checkpointing_enable()
    if hasattr(model,'enable_input_require_grads'): model.enable_input_require_grads()
    model.train()
    model.to('cuda' if torch.cuda.is_available() else 'cpu'); device=next(model.parameters()).device
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=3e-5,betas=(.9,.999),eps=1e-8,weight_decay=.01)
    import transformers, peft
    gpu={'name':torch.cuda.get_device_name(0),'total_memory':torch.cuda.get_device_properties(0).total_memory,'capability':torch.cuda.get_device_capability(0)} if torch.cuda.is_available() else {'name':'CPU'}
    (args.output/'environment.json').write_text(json.dumps({'python':sys.version,'torch':torch.__version__,'transformers':transformers.__version__,'peft':peft.__version__,'gpu':gpu,'base':BASE,'revision':REV,'started_unix':time.time()},indent=2))
    campaign_started=time.monotonic()
    validation_started=time.monotonic()
    baseline_validation_nll,baseline_format_nll=_validation_nll(model,validation,torch,device)
    validation_baseline_seconds=time.monotonic()-validation_started
    if time.monotonic()-campaign_started>args.max_seconds: raise TimeoutError('max-seconds exceeded during baseline validation')
    (args.output/'baseline_validation_nll.json').write_text(json.dumps({'use':'descriptive only; never optimized','by_track_language':baseline_validation_nll,'by_format_token':baseline_format_nll,'seconds':validation_baseline_seconds},indent=2))
    model.train()
    warm=max(1,math.ceil(steps*.05)); losses=[]; started=time.monotonic(); optimizer.zero_grad(set_to_none=True)
    gpu_start=gpu_end=None
    if torch.cuda.is_available(): gpu_start=torch.cuda.Event(enable_timing=True); gpu_end=torch.cuda.Event(enable_timing=True); gpu_start.record()
    for step in range(1,steps+1):
        lr=3e-5*(step/warm if step<=warm else .5*(1+math.cos(math.pi*(step-warm)/max(1,steps-warm))))
        for group in optimizer.param_groups: group['lr']=lr
        batch_losses=[]
        for row in encoded[(step-1)*16:step*16]:
            ids=torch.tensor([row['input_ids']],device=device); labels=torch.tensor([row['labels']],device=device)
            logits=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).logits[:,:-1,:].float()
            target=labels[:,1:]
            loss=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),target.reshape(-1),ignore_index=-100,reduction='sum')
            count=(target!=-100).sum()
            if not count: raise ValueError('empty shifted target')
            normalized=loss/count
            if not torch.isfinite(normalized): raise FloatingPointError(f'non-finite loss at update {step}')
            (normalized/16).backward(); batch_losses.append(float(normalized.detach()))
        norm=torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),1.0)
        if not torch.isfinite(torch.as_tensor(norm)): raise FloatingPointError(f'non-finite gradient at update {step}')
        optimizer.step(); optimizer.zero_grad(set_to_none=True); losses.append(sum(batch_losses)/16)
        (args.output/'progress.json').write_text(json.dumps({'completed_updates':step,'wall_seconds':time.monotonic()-started,'losses':losses,'supervised_tokens_by_track':token_counts,'supervised_tokens_by_track_language':token_counts_by_track_language,'provenance':provenance},indent=2))
        if not preflight and step in (128,256):
            val_started=time.monotonic()
            checkpoint_validation_nll,checkpoint_format_nll=_validation_nll(model,validation,torch,device)
            probe_rows=[row for track in ('code','math','agent') for lang in ('en','vi') for row in [next(item for item in validation if item['track']==track and item['lang']==lang)]]
            format_activation=_lora_activation_probe(model,probe_rows,torch,device)
            val_seconds=time.monotonic()-val_started
            model.train()
            checkpoint=args.output/f'checkpoints/step-{step:04d}'; (checkpoint/'adapter').mkdir(parents=True)
            model.save_pretrained(checkpoint/'adapter',safe_serialization=True)
            torch.save({'optimizer':optimizer.state_dict(),'python_rng':random.getstate(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],'data_position':step*16},checkpoint/'state.pt')
            (checkpoint/'metrics.json').write_text(json.dumps({'step':step,'losses':losses,'supervised_tokens_by_track':token_counts,'supervised_tokens_by_track_language':token_counts_by_track_language,'validation_nll_by_track_language':checkpoint_validation_nll,'validation_nll_by_format_token':checkpoint_format_nll,'lora_activation_by_format_token':format_activation,'validation_seconds':val_seconds,'provenance':provenance},indent=2))
        if time.monotonic()-campaign_started>args.max_seconds: raise TimeoutError(f'max-seconds exceeded after update {step}')
    if gpu_end is not None:
        gpu_end.record(); torch.cuda.synchronize(); gpu_seconds=gpu_start.elapsed_time(gpu_end)/1000
    else: gpu_seconds=0.0
    elapsed=time.monotonic()-started
    (args.output/'metrics.json').write_text(json.dumps({'coverage':args.coverage,'steps':steps,'preflight':preflight,'losses':losses,'wall_seconds':elapsed+validation_baseline_seconds,'gpu_seconds':gpu_seconds,'validation_baseline_seconds':validation_baseline_seconds,'projected_128_seconds':elapsed*8+2*validation_baseline_seconds if preflight else None,'projected_256_seconds':elapsed*16+3*validation_baseline_seconds if preflight else None,'supervised_tokens_by_track':token_counts,'supervised_tokens_by_track_language':token_counts_by_track_language,'baseline_validation_nll_by_track_language':baseline_validation_nll,'baseline_validation_nll_by_format_token':baseline_format_nll,'provenance':provenance},indent=2))
    (args.output/'environment.json').write_text(json.dumps({'python':sys.version,'torch':torch.__version__,'transformers':transformers.__version__,'peft':peft.__version__,'gpu':gpu,'base':BASE,'revision':REV},indent=2)+'\n')
    (args.output/'targets.json').write_text(json.dumps({'coverage':args.coverage,'modules':targets,'provenance':provenance},indent=2))


def _parity_rows(tokenizer):
    from bench import tools as tool_schemas
    rows=[]
    prompts={
        'en':[('Reply with the digit 2.','2'),('Return the word green.','green'),('State the result of 7 minus 4.','3'),('Reply with the word ready.','ready')],
        'vi':[('Trả lời bằng chữ số 3.','3'),('Trả lời bằng từ xanh.','xanh'),('Nêu kết quả của 8 trừ 5.','3'),('Trả lời bằng từ sẵn sàng.','sẵn sàng')],
    }
    for lang,pairs in prompts.items():
        for index,(question,answer) in enumerate(pairs):
            track='code' if index<2 else 'math'
            rows.append({'track':track,'lang':lang,'tools':tool_schemas({'track':track}),'messages':[{'role':'user','content':question},{'role':'assistant','content':answer}]})
    for lang in ('en','vi'):
        for index in range(2):
            prompt=('Use Python to calculate 1+1.' if lang=='en' else 'Dùng Python tính 1+1.')+f' Example {index+1}.'
            result=str(index+2)
            rows.append({'track':'agent','lang':lang,'tools':tool_schemas({'track':'agent'}),'messages':[{'role':'user','content':prompt},{'role':'assistant','content':None,'tool_calls':[{'id':f'p-{lang}-{index}','type':'function','function':{'name':'python','arguments':{'code':f'print({index+1}+1)'}}}]},{'role':'tool','tool_call_id':f'p-{lang}-{index}','content':result},{'role':'assistant','content':result}]})
        for index in range(2):
            rid=f'record-{lang}-{index}'; wid=f'decision-{lang}-{index}'
            prompt='Read the record and write its decision.' if lang=='en' else 'Đọc hồ sơ rồi ghi quyết định của nó.'
            rows.append({'track':'agent','lang':lang,'tools':tool_schemas({'track':'agent'}),'messages':[{'role':'user','content':prompt},
                {'role':'assistant','content':None,'tool_calls':[{'id':f'r-{lang}-{index}','type':'function','function':{'name':'read','arguments':{'key':rid}}}]},
                {'role':'tool','tool_call_id':f'r-{lang}-{index}','content':json.dumps({'key':rid,'decision':'approve'},ensure_ascii=False)},
                {'role':'assistant','content':None,'tool_calls':[{'id':f'w-{lang}-{index}','type':'function','function':{'name':'write','arguments':{'key':wid,'value':'approve'}}}]},
                {'role':'tool','tool_call_id':f'w-{lang}-{index}','content':'recorded'},
                {'role':'assistant','content':'Decision recorded.' if lang=='en' else 'Đã ghi quyết định.'}]})
    return [encode_conversation(row,tokenizer) for row in rows]


def _forward_logits(model,encoded,torch,device):
    model.eval(); outputs=[]
    with torch.no_grad():
        for row in encoded:
            ids=torch.tensor([row['input_ids']],device=device)
            logits=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).logits
            if not torch.isfinite(logits).all(): raise FloatingPointError('non-finite export parity logits')
            outputs.append((logits.cpu(),torch.tensor([row['labels']]).cpu()))
    return outputs


def _assert_adapter_parity(reference,candidate,torch):
    differences=[]; equal=total=0
    for (left,labels),(right,other_labels) in zip(reference,candidate):
        if left.shape!=right.shape or not torch.equal(labels,other_labels): raise ValueError('parity input/label mismatch')
        target=labels[:,1:]; mask=target!=-100; l=left[:,:-1,:].float(); r=right[:,:-1,:].float()
        ce_l=torch.nn.functional.cross_entropy(l.reshape(-1,l.shape[-1]),target.reshape(-1),ignore_index=-100,reduction='none').reshape(target.shape)
        ce_r=torch.nn.functional.cross_entropy(r.reshape(-1,r.shape[-1]),target.reshape(-1),ignore_index=-100,reduction='none').reshape(target.shape)
        differences.extend((ce_l[mask]-ce_r[mask]).abs().tolist())
        equal+=int(((l.argmax(-1)==r.argmax(-1))&mask).sum()); total+=int(mask.sum())
    delta=sum(differences)/len(differences) if differences else float('inf'); agreement=equal/total if total else 0
    if not math.isfinite(delta) or delta>.02 or agreement<.95: raise ValueError(f'adapter/merge parity failed: mean NLL delta={delta:.6f}, argmax={agreement:.4f}')
    return {'mean_abs_target_nll_delta':delta,'argmax_agreement':agreement,'targets':total}


def export_adapter(checkpoint,entry):
    torch,AutoModelForCausalLM,AutoTokenizer,_,PeftModel,_=_deps()
    import run
    entry.parent.mkdir(parents=True,exist_ok=True)
    if entry.exists(): raise FileExistsError(entry)
    parity_path=entry.parent/(entry.name+'.parity.json')
    if parity_path.exists(): raise FileExistsError(parity_path)
    base=run.snapshot(BASE,ROOT/'bases.json'); tokenizer=AutoTokenizer.from_pretrained(BASE,revision=REV,token=False)
    encoded=_parity_rows(tokenizer)
    model=AutoModelForCausalLM.from_pretrained(base,token=False,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True)
    model=PeftModel.from_pretrained(model,checkpoint,is_trainable=False)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model.to(device); model.eval()
    adapter_logits=_forward_logits(model,encoded,torch,device)
    model=model.merge_and_unload(safe_merge=True); model.eval()
    merged_logits=_forward_logits(model,encoded,torch,device)
    parity=_assert_adapter_parity(adapter_logits,merged_logits,torch)
    temp=entry.parent/(entry.name+'.merged-tmp'); served=entry.parent/(entry.name+'.rehydrated-tmp')
    if temp.exists() or served.exists(): raise FileExistsError(temp if temp.exists() else served)
    try:
        model.save_pretrained(temp,safe_serialization=True)
        entry.mkdir(parents=True)
        policy=json.loads((ROOT/'harness.json').read_text())
        if policy.get('base')!=BASE or policy.get('weights')!='base': raise ValueError('starter harness does not match pinned base policy')
        policy['weights']='custom'; policy['math']['reserve']=2048
        (entry/'harness.json').write_text(json.dumps(policy,indent=2)+'\n')
        run.export(temp,entry,base); run.check_weights(entry,base)
        names=set(run.header(entry/'model.safetensors'))
        targets=json.loads((Path(checkpoint).parents[2]/'targets.json').read_text())['modules']
        allowed={t.replace('model.language_model.','model.')+'.weight' for t in targets}
        unexpected=[name for name in names if not any(name.endswith(target) for target in allowed)]
        if unexpected: raise ValueError(f'export changed non-target tensors: {unexpected[:5]}')
        model.to('cpu'); del model
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        run.serving_folder(entry,base,served)
        restored=AutoModelForCausalLM.from_pretrained(served,token=False,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True).to(device)
        restored_logits=_forward_logits(restored,encoded,torch,device)
        for (merged,_),(rehydrated,_) in zip(merged_logits,restored_logits):
            if not torch.allclose(merged.float(),rehydrated.float(),rtol=.02,atol=.1): raise ValueError('merged/export-rehydrated logits parity failed')
        parity['rehydrated_logits']='passed'; parity['exported_tensors']=len(names)
        parity_path.write_text(json.dumps(parity,indent=2)+'\n')
    except BaseException:
        if entry.exists(): shutil.rmtree(entry)
        raise
    finally:
        if temp.exists(): shutil.rmtree(temp)
        if served.exists(): shutil.rmtree(served)


def self_test():
    try: import torch
    except ImportError as e: raise RuntimeError(f'PyTorch unavailable: {e}') from e
    class Fixture:
        pad_token_id=0
        def render(self,messages):
            parts=[]
            for message in messages:
                content=message.get('content') or ''
                if message['role']=='assistant' and message.get('tool_calls'):
                    content='CALL '+json.dumps(message['tool_calls'][0]['function']['arguments'],sort_keys=True)
                if message['role']=='assistant' and not message.get('reasoning') and not message.get('tool_calls'): content='<think></think>'+content
                header=message['role']
                if message['role']=='assistant' and message.get('tool_calls'):
                    header+=' to=python<|meta_sep|>json'
                parts.append(f"<|im_start|>{header}<|im_sep|>{content}<|im_end|>")
            return ''.join(parts)
        def tokenize(self,text):
            ids=[]; offsets=[]; i=0
            while i<len(text):
                if text.startswith('<|im_end|>',i): ids.append(999); offsets.append((i,i+len('<|im_end|>'))); i+=len('<|im_end|>')
                elif text.startswith('<|im_sep|>',i): ids.append(998); offsets.append((i,i+len('<|im_sep|>'))); i+=len('<|im_sep|>')
                else: ids.append(ord(text[i])); offsets.append((i,i+1)); i+=1
            return ids,offsets
        def apply_chat_template(self,messages,tokenize=False,add_generation_prompt=False,tools=None):
            self.last_tools=tools
            text=self.render(messages); return self.tokenize(text)[0] if tokenize else text
        def __call__(self,text,**kwargs):
            ids,offsets=self.tokenize(text); return {'input_ids':ids,'offset_mapping':offsets}
        def convert_tokens_to_ids(self,token): return {'<|im_end|>':999,'<|im_sep|>':998}[token]
    row={'track':'agent','tools':[{'type':'function','function':{'name':'read'}}],'messages':[{'role':'system','content':'policy'},{'role':'user','content':'question'},{'role':'assistant','content':'','tool_calls':[{'function':{'arguments':{'key':'x'}}}]},{'role':'tool','content':'secret result'},{'role':'assistant','content':'done'}]}
    fixture=Fixture(); out=encode_conversation(row,fixture); rendered=fixture.render(row['messages'])
    def supervised(text):
        start=rendered.index(text); end=start+len(text)
        return [label for label,(lo,hi) in zip(out['labels'],out['offset_mapping']) if lo>=start and hi<=end and hi>lo]
    if any(x!=-100 for x in supervised('policy')+supervised('question')+supervised('secret result')): raise AssertionError('system/user/tool results supervised')
    if not any(x!=-100 for x in supervised('CALL')): raise AssertionError('serialized tool call not supervised')
    if not any(x!=-100 for x in supervised('to=python')): raise AssertionError('tool routing header not supervised')
    if any(kind!='tool_header' for kind,(lo,hi) in zip(out['target_kinds'],out['offset_mapping']) if lo>=rendered.index('to=python') and hi<=rendered.index('to=python')+len('to=python')): raise AssertionError('tool routing tokens misclassified')
    if not any(kind=='tool_body' for kind in out['target_kinds']): raise AssertionError('tool-call body was not categorized')
    if not any(kind=='assistant_text' for kind in out['target_kinds']): raise AssertionError('assistant text was not categorized')
    if not any(x!=-100 for x in supervised('<|im_sep|>')): raise AssertionError('assistant separator not supervised')
    if any(x!=-100 for x in supervised('<think></think>')): raise AssertionError('empty think scaffold supervised')
    ends=[m.end()-len('<|im_end|>') for m in re.finditer(r'<\|im_start\|>assistant.*?<\|im_end\|>',rendered,re.S)]
    end_labels=[label for label,(lo,hi) in zip(out['labels'],out['offset_mapping']) if any(lo==end for end in ends)]
    if len(ends)!=2 or len(end_labels)!=2 or any(label!=999 for label in end_labels): raise AssertionError('assistant im_end targets missing')
    separators=[m.start() for m in re.finditer(r'<\|im_sep\|>',rendered)]
    separator_labels=[label for label,(lo,hi) in zip(out['labels'],out['offset_mapping']) if any(lo==start for start in separators)]
    if sum(label==998 for label in separator_labels)!=2: raise AssertionError('assistant im_sep targets missing')
    if fixture.last_tools!=row['tools']: raise AssertionError('tool schemas were not passed to the chat template')
    if len(out['input_ids'])!=len(out['labels']) or len(out['labels'])!=len(out['offset_mapping']) or fixture.pad_token_id in out['input_ids']: raise AssertionError('unexpected padding or label length mismatch')
    if len(out['target_kinds'])!=len(out['input_ids']) or any((label!=-100)!=(kind is not None) for label,kind in zip(out['labels'],out['target_kinds'])): raise AssertionError('format target labels are not aligned')
    base=torch.nn.Linear(3,2,bias=False); x=torch.ones(1,3); a=torch.nn.Linear(3,1,bias=False); b=torch.nn.Linear(1,2,bias=False)
    torch.nn.init.ones_(a.weight); torch.nn.init.zeros_(b.weight)
    if not torch.equal(base(x),base(x)+b(a(x))): raise AssertionError('zero-init adapter changed output')
    (base(x)+b(a(x))).sum().backward()
    if b.weight.grad is None or not torch.isfinite(b.weight.grad).all() or not b.weight.grad.abs().sum(): raise AssertionError('LoRA gradient invalid')
    print('CPU fixture masking and LoRA arithmetic passed; pinned integration not checked')


def main():
    parser=argparse.ArgumentParser(); modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--self-test',action='store_true'); modes.add_argument('--export-checkpoint',type=Path); modes.add_argument('--coverage',choices=('broad','qv')); modes.add_argument('--preflight',action='store_true')
    parser.add_argument('--data',type=Path); parser.add_argument('--output',type=Path); parser.add_argument('--max-steps',type=int,choices=(128,256)); parser.add_argument('--max-seconds',type=float); parser.add_argument('--entry',type=Path)
    args=parser.parse_args()
    if args.self_test: self_test(); return
    if args.export_checkpoint:
        if not args.entry: parser.error('--export-checkpoint requires --entry')
        export_adapter(args.export_checkpoint,args.entry); return
    if args.preflight:
        if not all((args.data,args.output,args.max_seconds)): parser.error('preflight requires --data --output --max-seconds')
        args.coverage=args.coverage or 'broad'; args.max_steps=16
    elif not all((args.data,args.output,args.max_steps,args.max_seconds,args.coverage)): parser.error('training requires --data --output --coverage --max-steps --max-seconds')
    if args.max_seconds<=0: parser.error('--max-seconds must be positive')
    started=time.monotonic()
    try: train(args)
    except BaseException as exc:
        if args.output and args.output.exists():
            (args.output/'failure.json').write_text(json.dumps({'status':'failed','error':f'{type(exc).__name__}: {exc}','elapsed_seconds':time.monotonic()-started,'time':time.time()},indent=2)+'\\n')
        raise
if __name__=='__main__': main()
