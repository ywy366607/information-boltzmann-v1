"""Read-only alternating decode layouts on one restored complete real body."""
import argparse,gc,json,statistics,time
from pathlib import Path
from contextlib import contextmanager
import torch
from scripts.ib_local import compressed_checkpoint
from scripts.prepare_shared_learning_body import restored,release,metadata
from scripts.ib_local.language_action import peek
from scripts.ib_local.past_present_coevolution import rebuild_workspace_runtime
from scripts.ib_local.run_causal_water_reply import sha256_file


def run(args):
    original=compressed_checkpoint.checkpoint_stream
    @contextmanager
    def staged(path,**kwargs):
        kwargs.setdefault('max_buffer_bytes',4*1024**3)
        kwargs.setdefault('spool_directory',args.work/'spool')
        with original(path,**kwargs) as stream:yield stream
    compressed_checkpoint.checkpoint_stream=staged
    meta=metadata(args.source)
    loaded=restored(args.source,args.work/'body',args.work/'runtime',adopt=False)
    e=loaded.engine;f=e.model.body.coevolution;full=f.slots
    old=meta['config']['past_present_coevolution']['baseline_slots'];rank=f.rank
    saved={n:getattr(f,n) for n in ('anchors','slots_id','versions','valid','preference')}
    recurrent=e.recurrent;dec=e.decision;graphs={full:dec};times={old:[],full:[]}
    def layout(count):
        f.slots=count
        for name,value in saved.items():
            f._buffers[name]=value[:,:count] if name=='anchors' else value[:count]
        e.recurrent=recurrent[...,:recurrent.shape[-1]-(full-count)*rank].contiguous()
        if count not in graphs:
            e.decision=dec;rebuild_workspace_runtime(e);graphs[count]=e.decision
        else:e.decision=graphs[count]
    try:
        probability=peek(e.table,int(e.pending))
        for count in (old,full):
            layout(count)
            for _ in range(8):
                e.decision.start(e.recurrent);e.decision.step(int(e.pending),probability)
            torch.cuda.synchronize()
        for repeat in range(10):
            for count in ((old,full) if repeat%2==0 else (full,old)):
                layout(count);e.decision.start(e.recurrent);torch.cuda.synchronize()
                start=time.perf_counter();e.decision.step(int(e.pending),probability);torch.cuda.synchronize()
                times[count].append(time.perf_counter()-start)
        assert all(bool(graph.step_bundles)==bool(dec.step_bundles) for graph in graphs.values())
        result=dict(source=str(args.source),source_sha256=meta['checkpoint_sha256'],
            scope='same restored 31M weights, physical anchor, old work cells, read identities, byte and table row; zero-padded capacity layouts; warm eight, alternate AB/BA ten repetitions; no growth/whole-life speed claim',
            slots=dict(old=old,expanded=full),samples={str(k):v for k,v in times.items()},
            median_seconds={str(k):statistics.median(v) for k,v in times.items()},
            fused_step=bool(dec.step_bundles),handover_capture=hasattr(dec,'_capture_handover_budget'),
            world_events=0,optimizer_updates=0,paid_calls=0,
            code_sha256={name:sha256_file(Path(__file__).resolve().parents[1]/name) for name in (
                'scripts/benchmark_expanded_memory_decode.py','scripts/ib_local/relation_read_adoption.py',
                'scripts/ib_local/past_present_coevolution.py','scripts/ib_local/coev_decode_fused.py')})
        assert sha256_file(args.source)==meta['checkpoint_sha256']
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(dict(median_seconds=result['median_seconds'],fused_step=result['fused_step'],handover_capture=result['handover_capture']),ensure_ascii=False),flush=True)
    finally:
        f.slots=full
        for name,value in saved.items():f._buffers[name]=value
        e.recurrent=recurrent;e.decision=dec
        release(loaded);del loaded,e,graphs;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','work','report'):p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
