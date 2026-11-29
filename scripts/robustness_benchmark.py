"""Run a small, transparent code-mixed invariance benchmark against the live pipeline.
Usage: python scripts/robustness_benchmark.py [--track classical|transformer]
Outputs eval/robustness_results.csv. These are hand-authored test variants, not training data.
"""
from __future__ import annotations
import argparse, csv
from pathlib import Path
from src.pipeline import triage

CASES = [
    ("streetlight_01", "4th A main road nalli yeradu light work agtilla, 3 days aaytu", [
        "4th A main road nalli eradu light work agtilla, 3 days aaytu",
        "4th A main road nalli 2 light work agtilla, 3 days aaytu",
        "4th A main road alli ಎರಡು light work ಆಗುತ್ತಿಲ್ಲ, 3 days ಆಯಿತು",
        "Two lights are not working on 4th A Main Road for 3 days",
    ]),
    ("pothole_01", "Silk Board hatra huge pothole ide", [
        "Silkboard hatra big pothol ide",
        "Huge pothole near Silk Board",
        "Silk Board ಹತ್ತಿರ ದೊಡ್ಡ pothole ಇದೆ",
        "Silk Board junction road has a large pothole",
    ]),
    ("water_01", "Whitefield alli 5 days inda neeru barthilla", [
        "Whitefield alli 5 days inda neeru bartilla",
        "White Field no water for five days",
        "Whitefield ನಲ್ಲಿ ಐದು ದಿನಗಳಿಂದ ನೀರು ಬರುತ್ತಿಲ್ಲ",
        "No water supply in Whitefield for 5 days",
    ]),
]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--track', choices=['classical','transformer'], default='classical'); args=ap.parse_args()
    rows=[]
    for case_id, original, variants in CASES:
        for idx, text in enumerate([original]+variants):
            try:
                p=triage(text, track=args.track)
                rows.append({"case_id":case_id,"variant":idx,"text":text,"text_clean":p.get('text_clean',''),
                    "department":p.get('department',''),"urgency":p.get('urgency',''),"location":p.get('location',''),
                    "issue_type":p.get('issue_type',''),"status":p.get('status',''),"error":""})
            except Exception as e:
                rows.append({"case_id":case_id,"variant":idx,"text":text,"text_clean":"","department":"","urgency":"","location":"","issue_type":"","status":"error","error":str(e)})
    # Consistency is measured per case against its original variant.
    for r in rows:
        base=next(x for x in rows if x['case_id']==r['case_id'] and x['variant']==0)
        r['matches_original_department']=str(r['department']==base['department']).lower()
        r['matches_original_urgency']=str(r['urgency']==base['urgency']).lower()
        r['matches_original_location']=str(r['location']==base['location']).lower()
    path=Path('eval/robustness_results.csv'); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    valid=[r for r in rows if not r['error']]
    denom=len(valid)
    print(f"Track: {args.track}; variants: {denom}; output: {path}")
    for key,label in [('matches_original_department','Department'),('matches_original_urgency','Urgency'),('matches_original_location','Location')]:
        n=sum(r[key]=='true' for r in valid)
        print(f"{label} consistency: {n}/{denom} = {n/denom:.1%}" if denom else f"{label}: no successful predictions")
    print('Note: consistency is not accuracy; the benchmark variants are manually authored.')
if __name__=='__main__': main()
