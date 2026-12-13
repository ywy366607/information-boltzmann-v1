from witness import *
paths={'contract':HERE/'sources/organization.md','history':HERE/'sources/organization_discussion.txt'}
if __name__=='__main__':
    torch.set_num_threads(1);out=[]
    for schedule in ('sequential','reverse'):
        for mode in ('base','full','local','shared_full'):
            s,t=run(mode,schedule,steps=24,paths=paths);out.append(s);print(pack(s),flush=True)
            with gzip.GzipFile(filename=str(HERE/f'new_{schedule}_{mode}.json.gz'),mode='wb',mtime=0) as f:f.write(pack(t).encode())
    (HERE/'holdout.json').write_text(json.dumps(out,indent=2))
