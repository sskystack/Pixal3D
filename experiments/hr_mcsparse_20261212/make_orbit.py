"""Build offline, synchronized 36-view comparisons and validate three fixed views."""
import base64
import csv
import json
from pathlib import Path
from statistics import mean
import argparse

SAMPLES = {"0_img":"龟壳","1_img":"塔楼","4_img":"人物","10_img":"盔甲"}
MODES = {"sdpa":"SDPA","bg":"Draft 50%","mc15":"MC-Sparse 15%",
         "cache50":"冻结补偿 Draft 50%","mc42":"MC-Sparse 42%"}


def data_url(path):
    return "data:image/"+path.suffix[1:]+";base64,"+base64.b64encode(path.read_bytes()).decode()


def build(root):
    dst=root/"orbit"
    template=Path(__file__).with_name("orbit.html").read_text()
    data=json.loads((root/"summary.json").read_text())
    all_rows=[]
    names=list(SAMPLES)
    for s in names:
        path=dst/s
        d=json.loads((path/"summary.json").read_text())
        assert d["sample"]==s and d["angles"]==list(range(5,360,10))
        assert d["center"]==data["images"][s]["center"] and d["extent"]==data["images"][s]["extent"]
        assert set(d["methods"])==set(MODES)
        for mode, rows in d["methods"].items():
            assert [r["az"] for r in rows]==d["angles"]
            primary=[r["rate"] for r in rows if r["az"] in (25,115,215)]
            assert primary==data["images"][s]["views"][mode]["rates"]
            for i,r in enumerate(rows):
                assert r["count"]==d["methods"]["sdpa"][i]["count"]
                assert r["rate"]==r["missing"]/r["count"]
                base=d["methods"]["bg"][i]
                all_rows.append(dict(sample=s,method=mode,better=r["rate"]<base["rate"],**r))
                name=f"{mode}-{r['az']}"
                r["src"]=data_url(path/(name+"."+d["format"]))
                if mode!="sdpa":
                    r["mask"]=data_url(path/(name+"-mask.png"))
        d["samples"]=SAMPLES
        if (root/"compare.html").is_file():
            d["returnLink"]="../compare.html#"+s
        d["labels"]=MODES
        output=dst/(s+".html")
        output.write_text(template.replace("/*DATA*/",json.dumps(d, ensure_ascii=False, separators=(",",":"))))
        print(output.name,output.stat().st_size)
    with (dst/"angles.csv").open("w",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    def aggregate(rows):
        worst=max(rows,key=lambda x:x["rate"])
        return dict(n=len(rows),lower_than_bg=sum(r["better"] for r in rows),
                    rate=mean(r["rate"] for r in rows),missing=sum(r["missing"] for r in rows),
                    average_depth_out=mean(r["depth_out"]/r["count"] for r in rows),
                    restored=sum(r["restored"] for r in rows),
                    peak={k:worst[k] for k in ("rate","sample","az","missing")})
    result={k:{m:aggregate([r for r in all_rows if (k=="all" or r["sample"]==k)
                            and r["method"]==m]) for m in MODES} for k in [*SAMPLES,"all"]}
    assert len(all_rows)==720 and result["all"]["sdpa"]["missing"]==0
    (dst/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    for m,r in result["all"].items():
        print(m,round(100*r["rate"],6),r["lower_than_bg"],r["peak"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    build(parser.parse_args().root)
