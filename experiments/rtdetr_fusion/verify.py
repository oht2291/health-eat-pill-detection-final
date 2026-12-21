"""63·89번의 저장 점수와 합성 예제를 점검한다. --project로 원래 예측을 대조할 수 있다."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import argparse
import csv
import hashlib
import io
import json
import math
import struct

DATA = Path(__file__).resolve().parent / "results"
PAIR = PAIR_IOU = 0.75
SHARE, ANCHOR = 0.10, 0.25
RT_MIN, RT_NMS = 0.25, 0.70
FIELDS = "annotation_id image_id category_id bbox_x bbox_y bbox_w bbox_h score".split()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


# 팀 공통 evaluate.py와 같은 원본 픽셀 xyxy 기준이다.
def box_iou(first, second):
    x1, y1, x2, y2 = first
    a1, b1, a2, b2 = second
    overlap = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
    union = (x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - overlap
    return overlap / union if union > 0 else 0.0

# 63번의 WBF, RT 중복 제거, 좌표 보정 순서를 유지한다.
def combine_image(primary, helper, weights, threshold, minimum):
    pool = []
    for rows, weight in zip((primary,helper),weights,strict=True):
        pool.extend((c, s*weight, box) for c,s,box in rows if s >= minimum)
    groups = []
    # 동점은 입력 순서를 유지하고, IoU가 같은 묶음은 마지막 묶음을 택한다.
    for c, value, box in sorted(pool,key=lambda row:-row[1]):
        target, best = None, threshold
        for group in groups:
            if group["code"] != c:
                continue
            overlap = box_iou(box,group["box"])
            if overlap >= best:
                target, best = group, overlap
        if target is None:
            target = {"code":c, "members":[], "box":box}
            groups.append(target)
        members = target["members"]
        members.append((value,box))
        total = sum(score for score,_ in members)
        if len(members)>1:
            target["box"] = tuple(sum(score*b[j] for score,b in members)/total for j in range(4))
        target["score"] = min(1.,total/sum(weights))
    ordered = sorted(groups,key=lambda g:-g["score"])
    # 추가 NMS나 상위 4개 제한 없이 점수 기준만 적용한다.
    return [g for g in ordered if g["score"] >= minimum] or ordered[:1]

def by_image(predictions):
    result = defaultdict(list)
    for i,c,s,box in predictions:
        result[i].append((c,s,box))
    for rows in result.values():
        rows.sort(key=lambda row:-row[1])
    return result

def rt_filter(rows):
    kept = []
    for c,s,b in rows:
        if s>=RT_MIN and not any(a==c and box_iou(b,z)>=RT_NMS for a,_,z in kept):
            kept.append((c,s,tuple(b)))
    return kept

def shift_coordinates(share,base_raw,rt):
    used = set()
    out_rows = []
    # 기존 신뢰도 순으로 가장 많이 겹치는 후보를 한 번만 쓴다.
    for i,c,s,b in base_raw:
        ov,j = max(((box_iou(b,r),j) for j,(k,_,r) in enumerate(rt[i])
                    if c==k and (i,j) not in used), key=lambda x:x[0],default=(0.,None))
        if ov>=PAIR_IOU:
            used.add((i,j))
            z = rt[i][j][2]
            b = tuple(x+share*(y-x) for x,y in zip(b,z))
        out_rows.append((i,c,s,b))
    return out_rows

def quantize(raw,images,mode,offset):
    # 네 모서리를 따로 정수화하거나, 너비와 중심을 먼저 보존한다.
    def q(x):
        return round(x+offset)
    result = []
    for i,c,s,(x,y,u,v) in raw:
        if mode=="xywh":
            a,b=q(x),q(y)
            w,h=q(u-x),q(v-y)
        elif mode=="corners":
            a,b=q(x),q(y)
            w,h=q(u)-a,q(v)-b
        elif mode=="size":
            a,b=round(x),round(y)
            w,h=q(u-x),q(v-y)
        elif mode=="center":
            w,h=round(u-x),round(v-y)
            a,b=q((x+u-w)/2),q((y+v-h)/2)
        elif mode=="offset":
            a,b=q(x),q(y)
            w,h=round(u-x),round(v-y)
        elif mode=="decimal":
            a,b,w,h=[round(value,offset) for value in (x,y,u-x,v-y)]
        else:
            raise ValueError(mode)
        a,b=max(a,0),max(b,0)
        w,h=min(w,int(images[i]["width"])-a),min(h,int(images[i]["height"])-b)
        if w>0 and h>0:
            result.append((i,c,round(s,4),(a,b,a+w,b+h)))
    return result



# 89번은 63번 좌표와 점수에서 각각 출발해 두 조건을 독립적으로 적용한다.
def displacement(a,b):
    return math.copysign(min(abs(a),abs(b)),a) if a*b>0 else 0.

def align(base,h1,rt,info):
    groups=[by_image(items) for items in [h1,rt]]
    used=[set(),set()]
    results={'63':base,'agree':[],'avg':[]}
    for i,c,s,box in base:
        picks=[]
        for n,pool in enumerate(groups):
            overlap,index=max(((box_iou(box,b),j) for j,(k,t,b) in enumerate(pool[i])
                              if k==c and t>=ANCHOR and (i,j) not in used[n]),default=(0,None))
            if overlap>=PAIR:
                picks.append((index,pool[i][index][2]))
        if len(picks)<2:
            for method in ('agree','avg'):
                results[method].append((i,c,s,box))
            continue
        for n,(idx,_) in enumerate(picks):
            used[n].add((i,idx))
        # 좌상단과 너비, 높이를 소수 둘째 자리로 저장한다.
        W,H=int(info[i]['width']),int(info[i]['height'])
        for key in ('agree','avg'):
            delta=displacement if key=='agree' else lambda a,b:(a+b)/2
            x,y,u,v=[z+SHARE*delta(a-z,b-z) for z,a,b in zip(box,picks[0][1],picks[1][1],strict=True)]
            x,y,w,h=[round(t,2) for t in (x,y,u-x,v-y)]
            coords=(x,y,min(x+w,W),min(y+h,H))
            assert 0<=x<coords[2]<=W and 0<=y<coords[3]<=H
            results[key].append((i,c,s,coords))
    return results

def conditional(base,rt,allowed):
    # 같은 위치에 서로 다른 두 클래스의 근거가 있을 때만 기존 점수를 변경한다.
    initial,helper=by_image(base),by_image(rt)
    result=[]
    for i,c,s,b in base:
        near=[(k,t) for k,t,z in helper[i] if box_iou(b,z)>=PAIR]
        supported={k for k,t in near if t>=ANCHOR}
        supported.update(k for k,t,z in initial[i] if t>=ANCHOR and box_iou(b,z)>=PAIR)
        if c in allowed and len(supported)>=2:
            support=max((t for k,t in near if k==c),default=0.)
            s=round((1-SHARE)*s+SHARE*support,4)
        result.append((i,c,s,b))
    return result

def combine(vs,rt,supported_h2):
    # 두 연산은 서로의 출력을 참조하지 않고 동일한 63번에서 출발한다.
    scores=conditional(vs['63'],rt,supported_h2)
    joint=[(*a[:3],b[3]) for a,b in zip(scores,vs['agree'],strict=True)]
    assert all(a[:2]==b[:2] for a,b in zip(joint,vs['63'],strict=True))
    return {'63':vs['63'],'score':scores,'agree':vs['agree'],'joint':joint}

def ranks(items):
    groups=defaultdict(list)
    for j,r in enumerate(items):
        groups[r[1]].append(j)
    return {j:n for indices in groups.values() for n,j in enumerate(sorted(indices,key=lambda j:-items[j][2]))}



def encode(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\r\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def convert(row):
    x, y, w, h = [float(row[k]) for k in FIELDS[3:7]]
    return int(row['image_id']), int(row['category_id']), float(row['score']), (x,y,x+w,y+h)


def replay(project, audit):
    """입력 파일은 읽기 전용이다. 두 CSV를 메모리에서만 구성해 기존 SHA-256과 대조한다."""
    runs = project / 'runs'
    imgs = {}
    for file in (project/'data/raw/test_images').glob('*.png'):
        with file.open('rb') as f:
            header = f.read(24)
        assert header[:8] == b'\x89PNG\r\n\x1a\n' and int(file.stem) not in imgs
        w,h = struct.unpack('>II',header[16:24])
        imgs[int(file.stem)] = dict(width=w,height=h)
    assert len(imgs)==audit['images']
    yolo = by_image(map(convert,table(runs/'37_submission_inputs/submission_yolo11s_epoch24_epoch33_640_B_box_average.csv')))
    def faster(directory):
        raw = read(directory/'raw_test.json')
        codes = read(directory/'classes.json')
        return [(int(i),c,t,tuple(b)) for i,rows in raw.items() for c,t,*b in rows], set(codes['team']+codes['extra'])
    h2_rows,codes = faster(runs/'sora_h2/H2_raw_predictions')
    h1,other_codes = faster(runs/'sora_h1/H1_weights_and_all')
    assert codes==other_codes and len(codes)==115
    h2=defaultdict(list)
    for i,c,t,b in h2_rows:
        h2[i].append((c,t,b))
    # 72번에 보관한 동일한 31번째 RT 가중치의 원본 예측을 사용한다.
    path=next((p for p in runs.glob('72_*/*/rt_raw.json')
               if hashlib.sha256(p.read_bytes()).hexdigest()==audit['rt_raw_sha256']),None)
    if path is None:
        raise FileNotFoundError("72번의 동일한 rt_raw.json이 필요합니다.")
    raw=read(path)
    assert set(imgs)==set(yolo)==set(h2)=={r[0] for r in raw}=={r[0] for r in h1}
    rt={i:rt_filter(rows) for i,rows in by_image(raw).items()}
    boxes=[(i,g['code'],g['score'],tuple(g['box'])) for i in sorted(imgs)
           for g in combine_image(yolo[i],h2[i],(2.,1.),.55,.001)]
    adjusted=shift_coordinates(SHARE,boxes,rt)
    first=[]
    for j,(i,c,s,(x,y,u,v)) in enumerate(quantize(adjusted,imgs,'decimal',2),1):
        first.append(dict(zip(FIELDS,(j,i,c,x,y,round(u-x,2),round(v-y,2),s),strict=True)))
    assert len(first)==audit['rows']
    payload=encode(first)
    assert hashlib.sha256(payload).hexdigest()==audit['sha256']['63'], '63번 결과 불일치'
    original=list(csv.DictReader(io.StringIO(payload.decode('utf8'))))
    base=list(map(convert,original))
    candidate=combine(align(base,h1,raw,imgs),raw,codes)['joint']
    rows=[r.copy() for r in original]
    for row,(i,c,s,(x,y,u,v)) in zip(rows,candidate,strict=True):
        for key,t in zip(FIELDS[3:7],(x,y,u-x,v-y),strict=True):
            if abs(float(row[key])-t)>1e-8:
                row[key]=f'{t:.2f}'
        if float(row['score'])!=s:
            row['score']=f'{s:.4f}'
    parsed=list(map(convert,rows))
    assert ranks(base)==ranks(parsed)
    assert sum(a[2]!=b[2] for a,b in zip(base,parsed,strict=True))==audit['changes']['scores']
    assert sum(a[3]!=b[3] for a,b in zip(base,parsed,strict=True))==audit['changes']['boxes']
    assert hashlib.sha256(encode(rows)).hexdigest()==audit['sha256']['89'], '89번 결과 불일치'
    print("63·89번 저장 CSV와 SHA-256 일치. 각 842장, 4,305행")


def check():
    # 아래 상자는 합성 예제다. 실제 검증 점수와 구분한다.
    box=(0,0,100,100)
    other=(3,0,103,100)
    fused=combine_image([(1,.9,box)],[(1,.9,other),(2,.6,box)],(2.,1.),.55,.001)
    assert len(fused)==2 and math.isclose(fused[0]['box'][0],1)
    assert [displacement(x,y) for x,y in [(2,5),(-5,-2),(5,-3)]]==[2,-2,0]
    base=[(1,1,.9,box),(1,1,.8,box)]
    rt=by_image([(1,1,.7,other)])
    moved=shift_coordinates(.1,base,rt)
    assert math.isclose(moved[0][3][0],.3) and moved[1]==base[1]
    assert shift_coordinates(.1,base,by_image([(1,2,.9,other)]))==base
    scores=table(DATA/'validation.csv')
    assert len(scores)==20
    for row in scores:
        aps=[float(row[f'ap{v}']) for v in range(75,96,5)]
        assert all(0<=v<=1 for v in aps)
        assert math.isclose(mean(aps),float(row['map75_95']),abs_tol=1e-10)
        assert math.isclose(aps[-1],float(row['map95']),abs_tol=1e-10)
    print("합성 예제 통과 · 20개 조건의 저장 AP 평균 일치")
    for row in scores:
        if row['variant'] in ['YH','RT alone','all_decimal','63','joint']:
            print(row['images'],'장',row['variant'],f"{float(row['map75_95']):.6f}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("검사에는 Python 최적화 옵션을 끄세요.")
    parser=argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, help='원본 예측·테스트 이미지가 있는 프로젝트 루트')
    args=parser.parse_args()
    check()
    if args.project:
        replay(args.project.resolve(),read(DATA/'audit.json'))
