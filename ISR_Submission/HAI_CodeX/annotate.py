"""Typeset notes next to the original vector figures without altering those files.

Use a Python with reportlab and pypdf. Font paths can be supplied in HAI_FONTS.
All reported figures refer to the stored paired seed 1000 and 2026 simulations.
"""
import csv
from io import BytesIO
import os
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from pypdf import PdfReader, PdfWriter, Transformation
import settings as cfg

BASE=cfg.ROOT
OUT=BASE/'HAI_explained.pdf'
W,H=1080,756
INK='#152C3F'
MID='#445E6D'
GRID='#C9D8DE'
A='#B3471E'
HUMAN='#364754'
TEAL='#086F73'
PALE='#EDF5F5'


def setup_fonts():
    import reportlab
    candidates=[Path(os.environ.get('HAI_FONTS','/opt/anaconda3/lib/python3.12/site-packages/matplotlib/mpl-data/fonts/ttf')),
                Path('/usr/share/fonts/truetype/dejavu')]
    try:
        from matplotlib import get_data_path
        candidates.append(Path(get_data_path())/'fonts'/'ttf')
    except ImportError:
        pass
    for path in candidates:
        if (path/'DejaVuSans.ttf').is_file():
            for name,kind in [('normal','DejaVuSans'),('bold','DejaVuSans-Bold')]:
                pdfmetrics.registerFont(TTFont(name,str(path/(kind+'.ttf'))))
            return
    fallback=Path(reportlab.__file__).parent/'fonts'
    for name,kind in [('normal','Vera'),('bold','VeraBd')]:
        pdfmetrics.registerFont(TTFont(name,str(fallback/(kind+'.ttf'))))


def text(c,x,y,s,size=12,weight='normal',col=INK,right=False):
    c.setFont(weight,size)
    c.setFillColor(HexColor(col))
    (c.drawRightString if right else c.drawString)(x,y,s)


def line(c,x,y,x2,y2,col=GRID,thickness=.85):
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(thickness)
    c.line(x,y,x2,y2)


def fill(c,x,y,w,h,color):
    c.setFillColor(HexColor(color))
    c.rect(x,y,w,h,stroke=0,fill=1)


def para(c,x,y,width,words,size=12.3,leading=17.35,col=MID):
    current=''
    for word in words.split():
        test=f'{current} {word}'.strip()
        if pdfmetrics.stringWidth(test,'normal',size)>width:
            text(c,x,y,current,size,col=col)
            y-=leading
            current=word
        else:
            current=test
    text(c,x,y,current,size,col=col)
    return y


def note(c,x,y,width,title,words,size=12.1,leading=17.1,title_size=13.5):
    assert pdfmetrics.stringWidth(title,'bold',title_size)<=width,(title,width)
    text(c,x,y,title,title_size,'bold')
    return para(c,x,y-24,width,words,size,leading)


def check_numbers():
    # Fixed prose belongs to these specific simulations. Fail on data drift.
    def rows(filename):
        with (cfg.RESULTS/'diagnostics'/filename).open() as f:
            return [r for r in csv.DictReader(f) if r['K']=='pooled' and r['training_steps']=='500']
    records=rows('mechanisms.csv')
    advice=next(r for r in records if r['advice_probability']=='0.75' and r['seed']=='1000')
    human=next(r for r in records if r['advice_probability']=='0.0' and r['seed']=='1000')
    for row, expected in [(human,{'states':350.0643,'best100':.884529,'hit10':.939333,
                       'ever_hit':1.,'first_best_given_hit':.131817,'backtrack_train':.106872}),
                       (advice,{'states':12.1872,'best100':.899011,'hit10':.08085,
                       'ever_hit':.494,'first_best_given_hit':.850135,'backtrack_train':.972717})]:
        assert all(abs(float(row[k])-v)<1e-6 for k,v in expected.items())
    for row in rows('paired_checks.csv'):
        assert .824<float(row['common_best_prob_a'])<.826
        assert .135<float(row['common_best_prob_h'])<.137
    for row in rows('paired_effects.csv'):
        if row['contrast']=='switched100_advised_minus_human':
            assert float(row['ci95_low'])<0<float(row['ci95_high'])
            assert round(float(row['estimate']),4)==.0003


def frame(c,page,heading,footer):
    text(c,46,H-28,'LEARNING WITH AI ADVICE',10.4,'bold',TEAL)
    text(c,1034,H-28,heading.upper(),10.4,'bold',MID,right=True)
    line(c,46,H-39,1034,H-39)
    line(c,46,45,1034,45)
    text(c,46,23,footer,10.1,col=MID)
    text(c,1034,23,f'{page:02d}  /  08',10.1,'bold',TEAL,right=True)


def wide(c,notes):
    line(c,46,223,1034,223,TEAL,1.05)
    for x,(title,body) in zip([46,383,720],notes):
        end=note(c,x,198,311,title,body)
        assert end>53,(title,end)


def tall(c,notes):
    line(c,778,102,778,658)
    for i,(title,body) in enumerate(notes):
        end=note(c,801,641-i*186,235,title,body,12.0,17.0,13.0)
        assert end>(641-i*186-166),(title,end)


def code_page(c):
    text(c,46,675,'How one experience can steer later search',23,'bold')
    text(c,46,647,'At 75% uptake, the learner follows the best one-bit move with probability 0.75. Otherwise it samples from its own policy.',13.5,col=MID)
    line(c,46,623,1034,623,TEAL)
    sections=[
        ('One update counts as coverage',
         'The learner updates the Q-value of the chosen move only. One update is enough to count a state as covered. At 72.7% of the states human-only learners covered, they tried just one of ten moves. A count of 350 says little about whether they learned the best move.'),
        ('Positive rewards can favor mediocre moves',
         'The reward is the fitness of the destination. A downhill move from 0.70 to 0.50 still earns 0.50. With all Q-values initially zero, the first SARSA update gives 0.8 × 0.50 = 0.40. The nine untried actions at that state stay at zero.'),
        ('The test makes that preference much stronger',
         'Softmax gives the tried move probability exp(0.4 / T) / [exp(0.4 / T) + 9]. The probability rises from 14.2% in training (T = 1) to 85.8% in the test (T = 0.1). An all-zero row gives every move 10%, so the learner can explore unfamiliar states.'),
        ('A fresh search keeps its best discovery',
         'Each evaluation resets the current state and best score, keeps Q fixed and makes 100 one-bit moves. The outcome is the best fitness seen from the new start through move 100. A learner can leave a strong solution and still receive credit for it.')]
    for i,(title,body) in enumerate(sections):
        y=594-i*126
        bottom=note(c,46,y,460,title,body,12.4,17.15,14.0)
        assert bottom>y-113,(title,bottom)
    x=544
    text(c,x,594,'What 500 moves produced',14,'bold')
    text(c,x,571,'Means per learner or per test, seed 1000',11.9,col=MID)
    fill(c,x,519,490,34,PALE)
    for pos,word,ch,right in [(x+9,'Measure',INK,False),(903,'Human only',HUMAN,True),(1023,'75% advice',A,True)]:
        text(c,pos,531,word,11.8,'bold',ch,right)
    data=[
        ('States with any update','350.1','12.2'),
        ('State-action pairs updated','471.3','16.0'),
        ('Immediate returns in training','10.7%','97.3%'),
        ('Distinct states in the test','56.2','63.5'),
        ('Best fitness by test move 10','0.7536','0.7446'),
        ('Best fitness by test move 100','0.8845','0.8990'),
        ('Fitness at the final position','0.5916','0.6686'),
        ('Tests finding the global peak','8.2%','13.9%')]
    for i,(metric,h,a) in enumerate(data):
        y=496-i*35
        bold='bold' if i in (0,5) else 'normal'
        text(c,x+9,y,metric,12.1,bold)
        text(c,903,y,h,12.1,bold,HUMAN,True)
        text(c,1023,y,a,12.1,bold,A,True)
        line(c,x,y-12,1034,y-12)
    end=note(c,x,211,488,'Why so many returns?',
        'Advice selects the best neighbor even when every move goes downhill. From a local peak the next best move can lead straight back. Both directions can earn positive rewards, reinforcing the pair. An immediate return means the state equals the one two moves ago.',12.1,16.8,13.3)
    assert end>78,end
    text(c,46,67,'Code guide     Individual.py   39-82, 93-146, 148-177      /      Organic_experiential_learning.py   49-118      /      preview.py   26-35      /      advice.cpp   15-35',
         10.35,'bold',TEAL)


PAGES=[
('Search mechanism','06_encounters',
 'Seed 1000 compares 20,000 learners per group on the same 200 landscapes. The independent run gives a final gap of +0.0147.',
 [('A   Time to reach a learned state',
   'A blank Q row makes each bit equally likely. Just 8.1% of advised searches reach an informed decision by move 10. By move 100, 29,640 of 60,000 do. The other 50.6% follow exactly the same path as their untrained counterpart.'),
  ('B   Advice improves the chosen move',
   'At the first informed decision, 85.0% of advised searches choose the best neighbor, versus 13.2% for human-only search. At states where both learned, the two policies assign that move 82.5% and 13.6% probability.'),
  ('C   Both groups shape the gap',
   'By move 100, advised learners score 0.8990, untrained learners 0.8919 and human-only learners 0.8845. The 0.0145 gap reflects a gain above random search on one side and a shortfall on the other.')]),
('Learning rule and scoring',None,
 'The numerical update is an illustration. The table reports measured outcomes. Both groups learn from every training move and receive no advice in the test.',[]),
('Paired diagnostic replays','07_replay_tests',
 'These replays change only evaluation. The original simulations remain intact. Each interval uses paired landscape means, with equal weight for each K.',
 [('Keep the first 10 moves',
   'With uniform moves from 11 to 100, the advised score falls to 0.8938 and the human-only score rises to 0.8935. The remaining gap is +0.0003, with a 95% interval from -0.0005 to +0.0010. Using Q later explains most of the original gap.'),
  ('Equalize the number of rows',
   'For each pair, randomly keep as many informed human-only rows as the advised learner has. The human-only score rises to 0.8925. The advised group still leads by 0.0066. The two groups still recall different states and moves.'),
  ('Shuffle the ten action labels',
   'Each state keeps its ten Q-values, now assigned to random bit flips. The advised score falls from 0.8990 to 0.8914. The remaining group gap shows that where and how often preferences constrain search can also matter.')]),
('Original figure 1   /   Three comparisons','01_three_horizons',
 'The original endpoint is best fitness through test move 100. The crossing times describe the mean curves in the first run.',
 [('A   The training lead reverses',
   'At 75% uptake, advised learners lead by 0.0237 after 100 training moves and trail by 0.0403 after 500. Repeated returns to a good pair of states keep current fitness high while leaving fewer opportunities to find a better peak.'),
  ('B   The full test favors advice',
   'Both the 50% and 75% groups lead at all five positive training budgets. The test restarts at a new state on the same landscape. It rewards finding a strong solution without help over the next 100 moves.'),
  ('C   Test length changes the answer',
   'After 500 training moves, the 75% group trails by 0.0090 at move 10 and leads by 0.0145 at move 100. Its gain over the intervening 90 moves is 0.1545, compared with 0.1309 for human-only learners.')]),
('Original figure 2   /   Time to search','02_unaided_search',
 'Each checkpoint uses the same three test starts and random draws per learner. Move 10 is an exploratory reading of the full 100-move test.',
 [('Why the early lead flips',
   'From 100 to 500 training moves, human-only learners increase coverage from 83 to 350 states. Their chance of reaching an informed decision by move 10 rises from 44.0% to 93.9%.'),
  ('Why the gains level off',
   'The advised group goes from 11.1 to 12.2 updated states. Its move-10 score improves by only 0.0005. Human-only learners gain 0.0131. They catch up through faster gains.'),
  ('What the crossing means',
   'After 500 training moves, the 75% group first pulls ahead at test move 24 in both runs. Q stays fixed throughout. Additional search gives learners more chances to use what they already learned.')]),
('Original figure 3   /   Experience and performance','03_uptake_and_coverage',
 'Coverage counts states with an update. The same-state comparison uses the nonzero rows shared by each matched learner pair.',
 [('Current and best differ',
   'At 75% uptake, current training fitness ends at 0.8719 versus 0.5075 for human-only learners. Best fitness ends lower, 0.9216 versus 0.9620. Revisiting a high peak helps one measure more than the other.'),
  ('Compare the same states',
   'After 500 moves, each pair shares 5.19 informed states on average. Across these exact states, the advised policy gives the best flip 82.5% probability. The human-only policy gives it 13.6%.'),
  ('Breadth alone falls short',
   'With 25% uptake, learners update 273.5 states and score 0.9157 on the full test. They visit just 26.1 distinct test states. Neither broad training coverage nor broad test exploration alone predicts success.')]),
('Original figure 4   /   Task complexity','04_complexity',
 'The baseline for all plotted differences is human-only training. The untrained comparison in the notes uses the zero-training checkpoint.',
 [('Early effects recur across K',
   'At every tested K, 75% uptake is ahead at test move 10 after 100 training moves and behind after 500. The human-only group has many more opportunities to use an updated row early in the test.'),
  ('Which benchmark matters?',
   'At K = 2, advised learners finish 0.0228 above untrained search. At K = 9, they finish 0.0052 below it but still beat human-only learners, who finish 0.0141 below it. Both groups can lose ground to random search.'),
  ('Local accuracy has limits',
   'Even at K = 9, advised learners choose the best neighbor at 83.8% of first informed decisions. Choosing a good next step can still concentrate search in a region that misses better solutions elsewhere.')]),
('Original figure 5   /   Advice uptake','05_uptake_sweep',
 'The adviser knows all ten immediate neighbor fitnesses. These are model outcomes under equal move budgets, with no delay, forgetting or task change.',
 [('When the reversal appears',
   'At each tested rate from 65% to 85%, the initial advantage reverses in training and at test move 10 as training grows from 100 to 500 moves. Both runs show this pattern. The grid gives no exact threshold.'),
  ('Moderate advice performs well',
   'After 500 training moves, the highest mean full-test score on this grid occurs at 20% uptake in both runs. At 25% the score is almost as high. These nearby estimates do not establish a unique optimal rate.'),
  ('What the model supports',
   'Heavy advice can slow gains in short unaided searches. Every positive uptake rate tested beats human-only training on pooled best fitness over all 100 moves. This design does not establish delayed loss of human skill.')])
]


def main():
    setup_fonts()
    check_numbers()
    overlays=BytesIO()
    c=Canvas(overlays,pagesize=(W,H),pageCompression=1,invariant=True)
    for i,(heading,key,footer,notes) in enumerate(PAGES,1):
        frame(c,i,heading,footer)
        if key is None:
            code_page(c)
        elif key.startswith(('02_','03_')):
            tall(c,notes)
        else:
            wide(c,notes)
        c.showPage()
    c.save()
    typed=PdfReader(overlays)
    result=PdfWriter()
    result.add_metadata({'/Title':'Learning with AI advice | Why 12 states can outperform 350',
                         '/Subject':'Paired NK search simulations and diagnostic replays'})
    for i,(heading,key,_,_) in enumerate(PAGES):
        page=typed.pages[i]
        if key:
            chart=PdfReader(BASE/'figures'/f'{key}.pdf').pages[0]
            cw,ch=float(chart.mediabox.width),float(chart.mediabox.height)
            if key.startswith(('02_','03_')):
                scale=766/cw
                x,y=5,(760-ch*scale)/2
            else:
                scale=min(1076/cw,489/ch)
                x,y=(W-cw*scale)/2,226+(489-ch*scale)/2
            page.merge_transformed_page(chart,Transformation().scale(scale).translate(x,y),over=False)
        result.add_page(page)
        result.add_outline_item(heading,i)
    with OUT.open('wb') as out:
        result.write(out)
    doc=PdfReader(OUT)
    assert len(doc.pages)==8
    for n,page in enumerate(doc.pages):
        words=' '.join(page.extract_text().split())
        assert 'LEARNING WITH AI ADVICE' in words and len(words)>850,(n,words)
    print('Verified all eight pages and bookmarks in',OUT.name)


if __name__=='__main__':
    main()
