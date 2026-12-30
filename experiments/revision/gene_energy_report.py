"""Independently check row identity/counts and the confusion matrices before writing the summary."""
import csv
import json
from pathlib import Path
from collections import Counter
from statistics import mean

base=Path(__file__).resolve().parent
out=base/'gene_energy_audit01'
report=json.loads((out/'report.json').read_text())
def read(path,delimiter):
    with path.open() as stream:
        return list(csv.DictReader(stream,delimiter=delimiter))
def key(row):
    return row['mirna_id'],row['mrna_id']
predictions=read(out/'pair_scores.csv',',')
scores={key(row):row for row in predictions}
development={key(row) for row in read(base/'Data/miRAW_Train_Validation.txt','\t')}
observed=set()
def verify(rows,reference):
    for method in ('original','baseline','energy'):
        counts=Counter((int(row['label']),float(row[method])>0.5) for row in rows)
        for entry,identifier in zip(((1,True),(0,False),(1,False),(0,True)),('tp','tn','fn','fp')):
            assert counts[entry]==reference[method][identifier]
for index in range(10):
    name=f'miRAW_Test{index}'
    rows=read(base/'Data'/(name+'.txt'),'\t')
    for row in rows:
        observed.add(key(row))
        assert row['label']==scores[key(row)]['label']
    verify([scores[key(row)] for row in rows],report[name])
assert set(scores)==observed and len(scores)==len(predictions)
clean=[row for row in predictions if key(row) not in development]
verify(clean,report['unique_unseen_pairs'])
lines=['# نتیجهٔ آزمون انرژی اتصال در سطح جفت miRNA–ژن','',
       f'تعداد جفت یکتا: {len(scores)}؛ تعداد جفت غایب از توسعه: {len(clean)}. هر جفت در هر فایل اصلی مطابق عضویت واقعی آن شمارش شد.',
       'دو طبقه‌بند روی دادهٔ آموزش برازش شدند؛ ارزیابی با وزن‌های ثابت، پنجرهٔ ۴۰، گام ۵، بیشینهٔ احتمال و آستانهٔ ۰٫۵ انجام شد. AP با احتمال پیوسته محاسبه شد.',
       '','| ارزیابی | مدل | AP | حساسیت | ویژگی | F1 |','|---|---|---:|---:|---:|---:|']
for group,label in [('macro_mean_10','میانگین ده تست'),('unique_unseen_pairs','جفت‌های یکتای غایب از توسعه')]:
    for model,title in [('original','خروجی اصلی checkpoint'),('baseline','طبقه‌بند پایه'),('energy','همان طبقه‌بند با انرژی')]:
        metrics=report[group][model]
        lines.append('| '+' | '.join([label,title]+[f'{metrics[k]:.4f}' for k in ('AP','recall','specificity','F1')])+' |')
    delta=100*(report[group]['energy']['AP']-report[group]['baseline']['AP'])
    lines.append(f'| اختلاف AP (واحد درصد) | انرژی منهای پایه | {delta:+.2f} | | | |')
lines+=['','اعداد بالا توصیفی‌اند. نبود جفت یکسان به معنی مستقل بودن ژن‌ها، miRNAها یا توالی‌های مشابه نیست. ده فایل نیز جفت‌های مشترک دارند. خروجی اصلی checkpoint همان طبقه‌بند پایهٔ مقایسه‌ای نیست.',
        'در نسخه ارسالی، حساسیت و ویژگی میانگین مدل اصلی به‌ترتیب ۰٫۹۳۸۲ و ۰٫۵۶۷۵ بوده است. هر اختلاف بازتولید باید پیش از استفاده برای مجله بررسی شود.']
native=report['macro_mean_10']['original']
match=(round(native['recall'],4),round(native['specificity'],4))==(.9382,.5675)
lines.append('تطبیق حساسیت و ویژگی مدل اصلی با مقاله در چهار رقم اعشار: '+('تأیید شد.' if match else 'تأیید نشد؛ پیش از ارسال بررسی شود.'))
(out/'نتیجه آزمون ژنی.md').write_text('\n'.join(lines),encoding='utf-8')
