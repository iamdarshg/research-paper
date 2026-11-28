import json,urllib.request,re,sys
ids=["2412.18696","1904.13210","2506.11430","2511.20587","2401.17603","2505.14521"]
out={}
for i in ids:
    u="http://export.arxiv.org/api/query?id_list="+i
    try:
        r=urllib.request.urlopen(u,timeout=40).read().decode("utf-8")
    except Exception as e:
        print(i,"FETCH FAIL",e); out[i]=None; continue
    t=re.search(r"<entry>.*?<title>(.*?)</title>",r,re.S)
    d=re.search(r"<published>(.*?)</published>",r,re.S)
    au=re.findall(r"<name>(.*?)</name>",r)
    out[i]={"title":" ".join(t.group(1).split()) if t else None,
            "published":d.group(1)[:10] if d else None,
            "authors":au[:6]}
    print(i,"|",out[i]["published"],"|",(out[i]["title"] or "")[:95])
    print("   ",", ".join(au[:6]))
json.dump(out,open("data/_priorart_verify.json","w"),indent=1)
