from run12 import *
if __name__=='__main__':
 w=sys.argv[1];out=[]
 for train in (11,22,33):
  for k in range(2):
   x=run12(train,102000+100*k+train,w,'linked','cert');out.append(x)
 with gzip.GzipFile(filename=str(HERE/(w+'_fixed.json.gz')),mode='wb',mtime=0) as f:f.write(json.dumps(out,separators=(',',':')).encode())
 from audit12 import audit
 aa=[audit(x) for x in out];(HERE/('audit_'+w+'_fixed.json')).write_text(json.dumps(aa));print(w,len(out),max(x['error'] for x in aa))
