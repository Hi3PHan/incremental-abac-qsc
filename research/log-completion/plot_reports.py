"""Standard scientific figures and full-followup survival from saved results only."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
SOURCE=Path(__file__).resolve().parent/'source'
sys.path[:0]=[str(SOURCE),str(SOURCE/'experiments')]
from completion_analysis import logical_rows
from src.incremental.survival import discrete_survival
from run_revision import write_csv,write_json,sha_file


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=a.output.resolve()
    frozen=json.loads((root/'frozen_protocol.json').read_text());profiles=['M0']+frozen['selected_methods'];dslist=['university','workforce','edocument']
    rows=logical_rows(root,'confirmation');figures=root/'figures';figures.mkdir(exist_ok=True)
    styles={'M0':('#222222','-'),'B':('#0072B2','--'),'C':('#D55E00','-.'),'BC':('#009E73',':'),'A':('#CC79A7','--'),'AB':('#56B4E9','-.'),'AC':('#E69F00',':'),'ABC':('#9467BD','--')}
    plt.rcParams.update({'font.size':9,'axes.titlesize':11,'svg.fonttype':'none','savefig.facecolor':'white'})
    fig,axes=plt.subplots(1,3,figsize=(11.5,3.8),sharey=True)
    full=[];medians=[]
    for ax,ds in zip(axes,dslist):
        horizon=0
        for profile in profiles:
            obs=[];max_followup=0
            for row in rows:
                if (row['dataset'],row['profile'])!=(ds,profile):continue
                for t in csv.DictReader((root/row['folder']/'targets.csv').open()):
                    obs.append(dict(duration=int(t['duration']),event=int(t['event'])))
                    max_followup=max(max_followup,int(t['followup']))
            observed_horizon=max((x['duration'] for x in obs),default=0)
            curve=discrete_survival(obs,observed_horizon)
            if curve and curve[-1]['survival']==0 and observed_horizon<3:
                curve=discrete_survival(obs,3)
            full.extend(dict(dataset=ds,profile=profile,**step) for step in curve)
            median=next((step['time'] for step in curve if step['survival']<=.5),None)
            medians.append(dict(dataset=ds,profile=profile,median=median,followup_max=max_followup,events=sum(t['event'] for t in obs),targets=len(obs)))
            color,ls=styles.get(profile,('#999999','--'));x=[-.04]+[step['time'] for step in curve];y=[1.]+[step['survival'] for step in curve]
            ax.step(x,y,where='post',color=color,linestyle=ls,linewidth=1.8,label=profile)
            ticks=[step for step in curve if step['censored']]
            ax.scatter([r['time'] for r in ticks],[r['survival'] for r in ticks],marker='|',color=color,s=45)
            horizon=max(horizon,3,observed_horizon)
        ax.axvline(3,color='#777777',ls=':',lw=1);ax.set_xlim(-.04,horizon+.1);ax.set_ylim(-.03,1.04)
        ax.set_title(ds.capitalize());ax.set_xlabel('Batches since activation');ax.set_xticks(range(horizon+1));ax.grid(alpha=.2)
    axes[0].set_ylabel('Probability not fully recovered, S(t)');axes[0].legend(loc='lower left',frameon=False)
    fig.suptitle('Descriptive pooled Kaplan–Meier; vertical line: RMST horizon H=3',fontsize=11)
    fig.tight_layout();fig.savefig(figures/'kaplan_meier.png',dpi=220);fig.savefig(figures/'kaplan_meier.svg');plt.close(fig)
    write_csv(root/'kaplan_meier_full_followup.csv',full);write_csv(root/'survival_medians.csv',medians)
    summary=list(csv.DictReader((root/'confirmation_summary.csv').open()))
    fig,axes=plt.subplots(1,3,figsize=(11.5,3.8),sharey=True)
    for ax,ds in zip(axes,dslist):
        grouped={}
        for r in summary:
            if r['dataset']!=ds or r['profile']=='P0' or r['review_precision']=='':continue
            key=(round(float(r['review_precision']),10),round(float(r['heldout_recovery_rate']),10))
            grouped.setdefault(key,[]).append(r['profile'])
        for i,((x,y),labels) in enumerate(sorted(grouped.items())):
            order=['M0','A','B','AB','C','AC','BC','ABC','efficient_simplified_generalize_compact','selected']
            labels=sorted(labels,key=order.index)
            name='/'.join('R+C' if label=='efficient_simplified_generalize_compact' else label for label in labels)
            role=labels[0]
            color=styles.get(role,('#888888','-'))[0]
            marker={'M0':'o','A':'v','B':'^','AB':'h','C':'s','AC':'*','BC':'D','ABC':'p','selected':'X','efficient_simplified_generalize_compact':'P'}[role]
            ax.scatter(x,y,color=color,marker=marker,s=44,label=name)
        xmax=max((x for x,y in grouped),default=.4)
        ax.set_xlim(0,max(.12,xmax*1.3));ax.set_ylim(-.025,1.08);ax.xaxis.set_major_formatter(PercentFormatter(1));ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlabel('Review precision');ax.set_title({'university':'University','workforce':'Workforce','edocument':'eDocument'}[ds]);ax.grid(alpha=.2)
        ax.legend(loc='lower left' if ds=='university' else 'upper right',frameon=False,fontsize=8)
    axes[0].set_ylabel('Full-target recovery');fig.suptitle('Same-budget confirmation: strategy-balanced means over ten request seeds',fontsize=11)
    fig.tight_layout();fig.savefig(figures/'precision_recovery.png',dpi=220);fig.savefig(figures/'precision_recovery.svg');plt.close(fig)
    median_table='\n\n## Full-followup Kaplan–Meier và median\n\n![Kaplan–Meier](figures/kaplan_meier.png)\n\n| Dataset | Profile | Events / targets | Median lag | Max follow-up |\n|---|---|---:|---:|---:|\n'
    for r in medians:median_table+=f"| {r['dataset']} | {r['profile']} | {r['events']}/{r['targets']} | {r['median'] if r['median'] is not None else 'chưa đạt'} | {r['followup_max']} |\n"
    median_table+='\nĐường KM gộp target là mô tả; CI ghép cặp của RMST và các mean chính vẫn lấy seed làm cluster. Dấu gạch đứng biểu thị censor; event=full recovery. Không kéo đường sau follow-up đã quan sát. Median trên đường gộp có thể khác median theo seed.\n'
    p=root/'REVIEW_PRECISION_RECOVERY_SURVIVAL.md';s=p.read_text();s=s.split('\n\n## Full-followup Kaplan–Meier và median')[0];p.write_text(s+median_table)
    p=root/'SO_SANH_CAI_TIEN_ABLATION.md';s=p.read_text();s=s.split('\n\n## Hình đối chiếu precision–recovery')[0];p.write_text(s+'\n\n## Hình đối chiếu precision–recovery\n\n![Precision–recovery](figures/precision_recovery.png)\n\nMỗi điểm dùng cùng cohort xác nhận; các nhãn trùng điểm/cấu hình được gộp. Hình này không ghép runtime của dev vào quality confirmation. P0 không review nên không có điểm RP giả bằng100%.\n')
    for name in ['SO_SANH_CAI_TIEN_ABLATION.md','REVIEW_PRECISION_RECOVERY_SURVIVAL.md']:
        path=root/name;text=path.read_text().replace('Gain/loss/tie seed','Δ dương/âm/bằng 0 (seed)')
        text=text.split('\n\n## Kết luận trên xác nhận')[0]
        text=text.replace('-0.000','0.000')
        lookup={(r['dataset'],r['profile']):r for r in summary}
        intervals={(r['dataset'],r['profile'],r['metric']):r for r in csv.DictReader((root/'paired_confidence_intervals.csv').open())}
        decisions=json.loads((root/'default_decision.json').read_text())['decisions']
        eligible=[d for d in decisions if d['eligible_for_consideration']]
        conclusion='\n\n## Kết luận trên xác nhận\n\n'
        if not eligible:
            conclusion+='Chưa có cấu hình mới đáp ứng đồng thời ba điều kiện không giảm RP, full recovery và permission recovery; giữ nguyên mặc định.\n\n'
        else:
            conclusion+=f"Có {len(eligible)} cặp cấu hình/domain đạt gate trên mean metrics; cần đọc CI và regression trước khi cân nhắc. Mặc định chưa tự động đổi.\n\n"
        conclusion+='Các ví dụ dưới đây mô tả kết quả hậu kiểm trong tập cấu hình đã khóa, không chọn lại tham số hoặc tạo profile riêng theo confirmation. Đơn vị Δ là điểm phần trăm.\n\n'
        for ds in dslist:
            base=lookup[ds,'M0'];candidates=frozen['selected_methods']
            best_rp=max(candidates,key=lambda p:float(lookup[ds,p]['review_precision']))
            best_full=max(candidates,key=lambda p:(float(lookup[ds,p]['heldout_recovery_rate']),float(lookup[ds,p]['review_precision'])))
            snippets=[]
            for profile in dict.fromkeys([best_rp,best_full]):
                r=lookup[ds,profile]
                parts=[]
                for label,key in [('RP','review_precision'),('full','heldout_recovery_rate'),('permission','target_coverage_micro')]:
                    delta=100*(float(r[key])-float(base[key]));parts.append(f'{label} {delta:+.2f}')
                interval=intervals[ds,profile,'heldout_recovery_rate']
                snippets.append(profile+': '+', '.join(parts)+f"; CI95% của Δ full [{100*float(interval['ci_low']):.2f}; {100*float(interval['ci_high']):.2f}]")
            conclusion+='- '+ds+': '+'; '.join(snippets)+'.\n'
        if ('workforce','C','heldout_recovery_rate') in intervals:
            interval=intervals['workforce','C','heldout_recovery_rate']
            if float(interval['delta'])< -1e-12:
                conclusion+=f"- Regression cần giữ: C trên Workforce giảm full {abs(100*float(interval['delta'])):.2f} điểm phần trăm, CI95% [{100*float(interval['ci_low']):.2f}; {100*float(interval['ci_high']):.2f}]. Không tắt C riêng cho Workforce sau khi đã xem xác nhận để tạo một kết quả xác nhận mới.\n"
        conclusion+='\nTrong bảng Δ: RP/recovery tăng là có lợi; RMST tăng là chờ lâu hơn. Cột đếm dương/âm chỉ là dấu chênh lệch, không tự đồng nghĩa gain/loss cho mọi metric. WSC khác tập quyền không cô lập tác dụng compaction.\n\n'
        conclusion+='Dev và queue dùng snapshot đầy đủ khác vì sửa bộ đọc reference/kiểu Constraint và cách hạch toán đánh giá trước freeze; SHA phần khai phá/configuration không đổi và được kiểm tra trong frozen_protocol.json/delivery_audit.json. Không sửa thuật toán, trọng số hoặc ngưỡng bằng kết quả xác nhận.\n'
        path.write_text(text+conclusion)
    meta=dict(matplotlib_version=matplotlib.__version__,controller_sha256=sha_file(Path(__file__)),files={str(p.relative_to(root)):sha_file(p) for p in sorted(figures.iterdir()) if p.is_file() and p.name not in {'manifest.json','visual_qa.json'}},
        method='Matplotlib; saved-data plots; no mining or configuration changes')
    write_json(figures/'manifest.json',meta)
    completion=json.loads((root/'completion.json').read_text())
    for name in completion['reports']:completion['reports'][name]=sha_file(root/name)
    completion['figures']=meta;write_json(root/'completion.json',completion)
    print('FIGURES WRITTEN',len(meta['files']))


if __name__=='__main__':main()
