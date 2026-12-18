"""Describe paired graph-path experiments without pooling requests as samples."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import statistics as st


def read(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def avg(rows, key):
    values = [float(r[key]) for r in rows if r.get(key) not in (None, '', 'None')]
    return st.mean(values) if values else None


def display(value, percentage=False):
    return 'N/A' if value is None else f'{value*100:.1f}%' if percentage else f'{value:.2f}'


def interval(values):
    rng = random.Random(20260923)
    b = sorted(st.mean(rng.choices(values, k=len(values))) for _ in range(10000))
    return b[249], b[9749]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.directory/'manifest.json').read_text())
    raw = read(args.directory/'summary.csv')
    rows = [r for r in raw if r['status'] == 'ok']
    keys = [(r['domain'], r['seed'], r['method']) for r in rows]
    assert len(keys) == len(set(keys)), 'Duplicate run key'
    expected = len(manifest['arguments']['domains'])*len(manifest['arguments']['seeds'])*len(manifest['arguments']['methods'])
    lines = ['# Thực nghiệm khai phá ORAL paths', '',
             f'{len(rows)}/{expected} run online thành công; {len(raw)-len(rows)} dòng lỗi. '
             'Một scenario = một graph và request tape theo domain × seed. Các phương pháp cùng scenario dùng cùng graph/tape; request không là mẫu độc lập.', '',
             'Đây là biến thể giới hạn dựa trên ORAL 2017, tích hợp vào pipeline DENY hiện tại; không phải bản tái hiện toàn bộ thuật toán gốc. Graph synthetic cố định, reviewer oracle, static guards tại root, tối đa 2 relational constraints; chưa đánh giá graph drift hoặc entity mới.', '',
             f'Seed: {manifest["arguments"]["seeds"]}; K={manifest["arguments"]["top_k"]}; 8 batch × {manifest["arguments"]["requests"]} request. '
             'Path L2/L3 giới hạn số reference edges mỗi vế; tổng hai vế ≤4; shortest-distance slack=1. Self có độ dài 0. WSC tăng theo độ dài path.', '',
             'Mọi arm dùng static triage/biclique và EWM–AHP. `direct` giới hạn reference paths ≤1; `path_no_feedback` tắt cả feedback qua batch và reuse trong shortlist, vẫn compaction. Vì vậy đây là ablation kết hợp feedback/reuse.', '',
             '## Kết quả theo graph', '',
             '| Graph | Arm | n | Target recovery | Quyền multi-hop | Review | Approved | WSC cuối | Wall/run (s) |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for domain in manifest['arguments']['domains']:
        for method in manifest['arguments']['methods']:
            group = [r for r in rows if r['domain']==domain and r['method']==method]
            if not group:
                continue
            lines.append(f'| {domain} | {method} | {len(group)} | '+ ' | '.join([
                display(avg(group,'heldout_recovery_rate'),True), display(avg(group,'multihop_permission_recovery'),True),
                display(avg(group,'total_reviewed')), display(avg(group,'total_approved')),
                display(avg(group,'final_policy_wsc')), display(avg(group,'wall_seconds'))])+' |')
    lines += ['', '## Phân bố từng run', '', '| Arm | Review mean ± SD | Review min–max | Recovery quyền mean ± SD |', '|---|---:|---:|---:|']
    for method in manifest['arguments']['methods']:
        group = [r for r in rows if r['method']==method]
        v = [float(r['total_reviewed']) for r in group]
        p = [float(r['permission_recovery_rate']) for r in group if r.get('permission_recovery_rate')]
        if v:
            sd = st.stdev(v) if len(v)>1 else 0
            recovery = f'{st.mean(p)*100:.2f}% ± {(st.stdev(p) if len(p)>1 else 0)*100:.2f}' if p else 'N/A'
            lines.append(f'| {method} | {st.mean(v):.2f} ± {sd:.2f} | {min(v):.0f}–{max(v):.0f} | {recovery} |')
    lines += ['', '## Chênh lệch ghép cặp', '',
              'CI percentile bootstrap 95%, 10.000 resamples ở cấp seed trong từng graph, RNG seed 20260923. '
              f'{len(manifest["arguments"]["seeds"])} seed/graph chỉ cho mô tả bất định hạn chế. '
              'CI suy biến tại recovery=100% không chứng minh khái quát hoặc tương đương.', '',
              '| Graph | So sánh (Δ = vế trái − vế phải) | Chỉ số | n cặp | Δ trung bình | CI 95% |', '|---|---|---|---:|---:|---|']
    index = {(r['domain'], r['seed'], r['method']): r for r in rows}
    for domain in manifest['arguments']['domains']:
        for treatment, baseline in [('path_l3','direct'), ('path_l3','path_l2'), ('path_l3','path_no_feedback')]:
            paired = [(index[domain,str(s),treatment], index[domain,str(s),baseline]) for s in manifest['arguments']['seeds']
                      if (domain,str(s),treatment) in index and (domain,str(s),baseline) in index]
            for a,b in paired:
                assert a['graph_sha256']==b['graph_sha256'] and a['tape_sha256']==b['tape_sha256']
            for key in ['permission_recovery_rate','total_reviewed','final_policy_wsc']:
                delta = [float(a[key])-float(b[key]) for a,b in paired if a.get(key) and b.get(key)]
                if delta:
                    lo,hi = interval(delta)
                    lines.append(f'| {domain} | {treatment} − {baseline} | {key} | {len(delta)} | {st.mean(delta):.3f} | [{lo:.3f}, {hi:.3f}] |')
    exact = [json.loads(p.read_text()) for p in args.directory.glob('*/*/exact_equivalence.json')]
    root = Path(__file__).resolve().parents[1]
    mismatches = [name for name,h in manifest['source_sha256'].items() if not (root/name).exists() or hashlib.sha256((root/name).read_bytes()).hexdigest()!=h]
    lines += ['', '## Kiểm tra và giới hạn', '',
              (f'- {sum(x["same_candidate_rank_review_trajectory"] for x in exact)}/{len(exact)} scenario kiểm tra: incremental và recompute có cùng candidate/rank/review trajectory.'
               if exact else '- Bộ chạy này không chứa cặp incremental/recompute để kiểm tra tương đương.'),
              f'- Tổng quyền cấp sai cuối run: {sum(int(r["excess_permissions"]) for r in rows)}. Kết quả này có oracle bảo vệ.',
              f'- Source hash khác manifest lúc phân tích: {len(mismatches)}. '+(', '.join(mismatches) if mismatches else ''),
              '- Runtime chứa oracle, global reference, tracemalloc và đánh giá; thứ tự arm được hoán đổi theo seed. Thời gian graph/path projection và sinh tape được lưu riêng; không diễn giải thành tốc độ production.',
              '- Baseline direct và path có cùng dữ liệu graph nhưng khác không gian giả thuyết. L3 tốt hơn L1, nếu quan sát thấy, chứng minh ích lợi của ngôn ngữ nhiều bước trên bộ synthetic được thiết kế; chưa chứng minh ưu thế trước các ReBAC miner khác.',
              '- WSC chỉ nên đối chiếu cùng recovery. No-change recovery là N/A. Các chỉ số triage_precision/false_policy_updates của harness cũ dựa vào nhãn ẩn không được báo cho replay không gắn nhãn.',
              '- Candidate trace và learned_rules.json giữ tên đường đi; graph.json và request_tape.json cho phép đối chiếu inputs trực tiếp.', '']
    offline_path = args.directory/'offline_acl.csv'
    if offline_path.exists():
        offline = read(offline_path)
        lines += ['## Đối chứng greedy với ACL đầy đủ', '',
                  'Seed từ permit ACL, sinh tối đa 2 constraints + 2 root guards, kiểm tra validity bằng toàn ACL rồi chọn marginal coverage/WSC; ID fallback khi cần. '
                  'Không có merge kế thừa/đầy đủ như paper. Không so review cost với online learners vì nguồn thông tin khác nhau.', '',
                  '| Graph | n | Số rule TB | WSC TB | ID fallback TB | Wall/run TB (s) |', '|---|---:|---:|---:|---:|---:|']
        for domain in manifest['arguments']['domains']:
            g = [r for r in offline if r['domain']==domain]
            if g:
                lines.append(f'| {domain} | {len(g)} | {avg(g,"rules"):.2f} | {avg(g,"wsc"):.2f} | {avg(g,"id_fallback_rules"):.2f} | {avg(g,"wall_seconds"):.2f} |')
    (args.directory/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(args.directory/'report.md')


if __name__ == '__main__':
    main()
