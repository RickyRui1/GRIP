# Paired Reflect Case Study

对比 A0 Main GRIP 与 A5 Reflect GRIP 的 eval100 轨迹。每个 case 标注机制类型、support overlap、REL/SUP 输出与最终答案。

## 1. 有效二跳成功

- ID: `5ac1a4745542991316484b82`
- Question: Para Hills West, South Australia lies within a city with what estimated population?
- Gold: `138,535`
- Support titles: `City of Salisbury, Para Hills West, South Australia`
- A0 prediction: `400,000`; retrievals: `1`
- A5 prediction: `138,535`; retrievals: `2`

**A0 trajectory**

- step 0: query=`Para Hills West, South Australia lies within a city with what estimated population?` support_hit=1 docs=['Para Hills West, South Australia', 'Gulfview Heights, South Australia', 'Para Hills, South Australia']
  output: `[INTERMEDIARY] Need evidence to answer the question. [RETRIEVE] Para Hills West, South Australia lies within a city with what estimated population?<|im_end|>`
  output: `[ANSWER] 400,000 [SOLVED]<|im_end|>`

**A5 trajectory**

- step 0: query=`Para Hills West South Australia lies within city with what estimated` support_hit=1 docs=['Para Hills West, South Australia', 'Gulfview Heights, South Australia', 'Para Hills, South Australia']
  output: `[INTERMEDIARY] Need evidence to answer the question. [RETRIEVE] Para Hills West South Australia lies within city with what estimated<|im_end|>`
- step 1: query=`City of Salisbury South Australia population estimate` support_hit=1 docs=['City of Salisbury', 'Wynn Vale, South Australia', 'Adelaide']
  output: `[REL_RELEVANT] [SUP_PARTIAL] [INTERMEDIARY] Current evidence identifies Para Hills West as part of the City of Salisbury, but does not provide the estimated population of the entire City of Salisbury. [RETRIEVE] City of Salisbury South Aust`
  output: `[REL_RELEVANT] [SUP_FULL] [ANSWER] 138,535 [SOLVED]<|im_end|>`

## 2. 有效二跳成功

- ID: `5a7c6c9d554299683c1c6302`
- Question: In what county was Duffy Jackson born?
- Gold: `Nassau County`
- Support titles: `Duffy Jackson, Freeport, New York`
- A0 prediction: `Bayfield County`; retrievals: `1`
- A5 prediction: `Nassau County`; retrievals: `2`

**A0 trajectory**

- step 0: query=`In what county was Duffy Jackson born?` support_hit=1 docs=['Walter A. Duffy', 'Keith Duffy (bassist)', 'Duffy Jackson']
  output: `[INTERMEDIARY] Need evidence to answer the question. [RETRIEVE] In what county was Duffy Jackson born?<|im_end|>`
  output: `[ANSWER] Bayfield County [SOLVED]<|im_end|>`

**A5 trajectory**

- step 0: query=`In what county was Duffy Jackson born` support_hit=1 docs=['Walter A. Duffy', 'Keith Duffy (bassist)', 'Duffy Jackson']
  output: `[INTERMEDIARY] Need evidence to answer the question. [RETRIEVE] In what county was Duffy Jackson born<|im_end|>`
- step 1: query=`Which county is Freeport located in New York` support_hit=1 docs=['Freeport, New York', 'New York County District Attorney', 'New York County Courthouse']
  output: `[REL_RELEVANT] [SUP_PARTIAL] [INTERMEDIARY] Current evidence identifies Duffy Jackson as a musician born in Freeport, New York, but does not specify which county in New York he was born in. [RETRIEVE] Which county is Freeport located in New`
  output: `[REL_RELEVANT] [SUP_FULL] [ANSWER] Nassau County [SOLVED]<|im_end|>`

## 3. 最终答案改善

- ID: `5ac3a76e554299741d48a2be`
- Question: Who released the song "With or Without You" first, Jai McDowall or U2?
- Gold: `U2`
- Support titles: `Believe (Jai McDowall album), With or Without You`
- A0 prediction: `Jai McDowall`; retrievals: `2`
- A5 prediction: `U2`; retrievals: `2`

**A0 trajectory**

- step 0: query=`Who released the song "With or Without You" first, Jai McDowall or U2?` support_hit=2 docs=['Believe (Jai McDowall album)', 'With or Without You', 'Jai Ho! (You Are My Destiny)']
  output: `[INTERMEDIARY] Need evidence to answer the question. [RETRIEVE] Who released the song "With or Without You" first, Jai McDowall or U2?<|im_end|>`
- step 1: query=`Jai McDowall song release date` support_hit=0 docs=['Bill Grainer', 'Brothers of the Road', 'Govinda Jaya Jaya']
  output: `[INTERMEDIARY] Evidence identifies Jai McDowall released 'With or Without You' but does not specify release date; need release dates of both artists. [RETRIEVE] Jai McDowall song release date<|im_end|>`
  output: `[ANSWER] Jai McDowall [SOLVED]<|im_end|>`

**A5 trajectory**

- step 0: query=`Who released song With or Without You first Jai McDowall U2` support_hit=2 docs=['Believe (Jai McDowall album)', 'With or Without You', 'Jai Ho! (You Are My Destiny)']
  output: `[INTERMEDIARY] Need evidence to answer the question. [RETRIEVE] Who released song With or Without You first Jai McDowall U2<|im_end|>`
- step 1: query=`U2 With or Without You release date` support_hit=0 docs=["All That You Can't Leave Behind", 'Mercy (Steve Jones album)', 'Achtung Baby']
  output: `[REL_RELEVANT] [SUP_PARTIAL] [INTERMEDIARY] Current evidence identifies Jai McDowall's release date for 'With or Without You' as 16 March 1987, but we need to confirm U2's release date. [RETRIEVE] U2 With or Without You release date<|im_end`
  output: `[REL_RELEVANT] [SUP_FULL] [ANSWER] U2 [SOLVED]<|im_end|>`

## 4. 最终答案改善

- ID: `5ae6363b55429929b0807af0`
- Question: When was the defending titlist of 2009–10 Biathlon World Cup – Pursuit Men born?
- Gold: `27 January 1974`
- Support titles: `2009–10 Biathlon World Cup – Pursuit Men, Ole Einar Bjørndalen`
- A0 prediction: `December 13, 2009`; retrievals: `1`
- A5 prediction: `27 January 1974`; retrievals: `2`

**A0 trajectory**

- step 0: query=`When was the defending titlist of 2009–10 Biathlon World Cup – Pursuit Men born?` support_hit=1 docs=['2009–10 Biathlon World Cup – Pursuit Men', '2009–10 Biathlon World Cup – Pursuit Women', '2010–11 Biathlon World Cup – Pursuit Men']
  output: `[INTERMEDIARY] Need evidence to answer the question. [RETRIEVE] When was the defending titlist of 2009–10 Biathlon World Cup – Pursuit Men born?<|im_end|>`
  output: `[ANSWER] December 13, 2009 [SOLVED]<|im_end|>`

**A5 trajectory**

- step 0: query=`When was defending titlist of 2009-10 Biathlon World Cup Pursuit Men born` support_hit=1 docs=['2009–10 Biathlon World Cup – Pursuit Men', '2009–10 Biathlon World Cup – Pursuit Women', '2010–11 Biathlon World Cup – Pursuit Men']
  output: `[INTERMEDIARY] Need evidence to answer the question. [RETRIEVE] When was defending titlist of 2009-10 Biathlon World Cup Pursuit Men born<|im_end|>`
- step 1: query=`Ole Einar Bjørndalen birth date` support_hit=1 docs=['Ole Einar Bjørndalen', '2008–09 Biathlon World Cup – Pursuit Men', 'Date of birth of Jesus']
  output: `[REL_RELEVANT] [SUP_PARTIAL] [INTERMEDIARY] Current evidence identifies the defending titlist as Ole Einar Bjørndalen, but his birth date is missing. [RETRIEVE] Ole Einar Bjørndalen birth date<|im_end|>`
  output: `[REL_RELEVANT] [SUP_FULL] [ANSWER] 27 January 1974 [SOLVED]<|im_end|>`

## 5. answer-in-context-but-wrong

- ID: `5a7133565542994082a3e65c`
- Question: What Kentucky county has a population of 60,316 and features the Lake Louisvilla neighborhood?
- Gold: `Oldham County`
- Support titles: `Lake Louisvilla, Louisville, Oldham County, Kentucky`
- A0 prediction: `Oldham County`; retrievals: `1`
- A5 prediction: `Jefferson County`; retrievals: `2`

**A0 trajectory**

- step 0: query=`What Kentucky county has a population of 60,316 and features the Lake Louisvilla neighborhood?` support_hit=2 docs=['Lake Louisvilla, Louisville', 'Oldham County, Kentucky', 'Casey County, Kentucky']
  output: `[INTERMEDIARY] Need evidence to answer the question. [RETRIEVE] What Kentucky county has a population of 60,316 and features the Lake Louisvilla neighborhood?<|im_end|>`
  output: `[ANSWER] Oldham County [SOLVED]<|im_end|>`

**A5 trajectory**

- step 0: query=`What Kentucky county has population of 60316 and features` support_hit=0 docs=['Casey County, Kentucky', 'Battle of Blue Licks', 'Kentucky County, Virginia']
  output: `[INTERMEDIARY] Need evidence to answer the question. [RETRIEVE] What Kentucky county has population of 60316 and features<|im_end|>`
- step 1: query=`Other Kentucky county with population 60316 and Lake Louisvilla neighborhood` support_hit=1 docs=['Lake Louisvilla, Louisville', 'Tompkinsville, Kentucky', 'Tara Conner']
  output: `[REL_RELEVANT] [SUP_PARTIAL] [INTERMEDIARY] Current evidence identifies Casey County, Kentucky, but we need to find another county with a population of 60,316 and Lake Louisvilla neighborhood. [RETRIEVE] Other Kentucky county with populatio`
  output: `[REL_RELEVANT] [SUP_FULL] [ANSWER] Jefferson County [SOLVED]<|im_end|>`

## 6. answer-in-context-but-wrong

- ID: `5ac55e835542993e66e82375`
- Question: Thomas Fitch defended John Henry Holliday when he was accused of killing men during the gunfight at the o.k. corral, when was that?
- Gold: `October 25, 1881`
- Support titles: `Doc Holliday, Thomas Fitch (politician)`
- A0 prediction: `October 26, 1881`; retrievals: `1`
- A5 prediction: `October 26, 1881`; retrievals: `2`

**A0 trajectory**

- step 0: query=`Thomas Fitch defended John Henry Holliday when he was accused of killing men during the gunfight at the o.k. corral, when was that?` support_hit=2 docs=['Thomas Fitch (politician)', 'Doc Holliday', 'O.K. Corral hearing and aftermath']
  output: `[INTERMEDIARY] Need evidence to answer the question. [RETRIEVE] Thomas Fitch defended John Henry Holliday when he was accused of killing men during the gunfight at the o.k. corral, when was that?<|im_end|>`
  output: `[ANSWER] October 26, 1881 [SOLVED]<|im_end|>`

**A5 trajectory**

- step 0: query=`Thomas Fitch defended John Henry Holliday when he was accused of killing men during gunfight` support_hit=2 docs=['Thomas Fitch (politician)', 'Doc Holliday', 'Hour of the Gun']
  output: `[INTERMEDIARY] Need evidence to answer the question. [RETRIEVE] Thomas Fitch defended John Henry Holliday when he was accused of killing men during gunfight<|im_end|>`
- step 1: query=`When did gunfight at ok corral occur` support_hit=0 docs=['James Riley (gunman)', 'O.K. Corral hearing and aftermath', 'Tombstone Historic District']
  output: `[REL_RELEVANT] [SUP_PARTIAL] [INTERMEDIARY] Current evidence identifies Thomas Fitch defending John Henry Holliday, but the date of the gunfight at the O.K. Corral is missing. [RETRIEVE] When did gunfight at ok corral occur<|im_end|>`
  output: `[REL_RELEVANT] [SUP_FULL] [ANSWER] October 26, 1881 [SOLVED]<|im_end|>`

## 7. over-retrieve 失败

- ID: `5ae70ed7554299572ea546a1`
- Question: Victor Varnada directed Twisted Fortune, which starred which brother of Eddie Murphy?
- Gold: `Charlie Murphy`
- Support titles: `Charlie Murphy, Twisted Fortune`
- A0 prediction: `Eddie Murphy`; retrievals: `1`
- A5 prediction: `Ike Barinholtz`; retrievals: `2`

**A0 trajectory**

- step 0: query=`Victor Varnada directed Twisted Fortune, which starred which brother of Eddie Murphy?` support_hit=2 docs=['Twisted Fortune', 'Charlie Murphy', 'Coming to America']
  output: `[INTERMEDIARY] Need evidence to answer the question. [RETRIEVE] Victor Varnada directed Twisted Fortune, which starred which brother of Eddie Murphy?<|im_end|>`
  output: `[ANSWER] Eddie Murphy [SOLVED]<|im_end|>`

**A5 trajectory**

- step 0: query=`Victor Varnada directed Twisted Fortune which starred which brother of Eddie` support_hit=1 docs=['Twisted Fortune', 'Coming to America', 'Eddie: Strongman']
  output: `[INTERMEDIARY] Need evidence to answer the question. [RETRIEVE] Victor Varnada directed Twisted Fortune which starred which brother of Eddie<|im_end|>`
- step 1: query=`Eddie Murphy brothers starring in Twisted Fortune` support_hit=0 docs=['Eddie Murphy Raw', 'Eddie Murphy Delirious', 'The PJs']
  output: `[REL_RELEVANT] [SUP_PARTIAL] [INTERMEDIARY] Current evidence identifies Victor Varnada as director of Twisted Fortune, but does not specify which brother of Eddie Murphy stars in the film. [RETRIEVE] Eddie Murphy brothers starring in Twiste`
  output: `[REL_RELEVANT] [SUP_FULL] [ANSWER] Ike Barinholtz [SOLVED]<|im_end|>`

## 8. over-retrieve 失败

- ID: `5ae3a8985542992f92d82329`
- Question: Politician Lyman Sherwood was born in what New York county?
- Gold: `Rensselaer County`
- Support titles: `Hoosick, New York, Lyman Sherwood`
- A0 prediction: `Rensselaer County`; retrievals: `2`
- A5 prediction: `Rensselaer County`; retrievals: `2`

**A0 trajectory**

- step 0: query=`Politician Lyman Sherwood was born in what New York county?` support_hit=1 docs=['Lyman Sherwood', 'Charles D. Sherwood', 'Slocum and Hannah Howland House']
  output: `[INTERMEDIARY] Need evidence to answer the question. [RETRIEVE] Politician Lyman Sherwood was born in what New York county?<|im_end|>`
- step 1: query=`Lyman Sherwood birth county` support_hit=0 docs=['Sherwood Equal Rights Historic District', 'California Birth Index', 'Lyman Paine']
  output: `[INTERMEDIARY] Evidence identifies Lyman Sherwood's birthplace as Hoosick, Rensselaer County, New York; missing his birth county. [RETRIEVE] Lyman Sherwood birth county<|im_end|>`
  output: `[ANSWER] Rensselaer County [SOLVED]<|im_end|>`

**A5 trajectory**

- step 0: query=`Politician Lyman Sherwood was born in what New York county` support_hit=1 docs=['Lyman Sherwood', 'Charles D. Sherwood', 'Slocum and Hannah Howland House']
  output: `[INTERMEDIARY] Need evidence to answer the question. [RETRIEVE] Politician Lyman Sherwood was born in what New York county<|im_end|>`
- step 1: query=`Lyman Sherwood birthplace New York county` support_hit=0 docs=['Sherwood Equal Rights Historic District', 'Lyman Post', 'New York County District Attorney']
  output: `[REL_RELEVANT] [SUP_PARTIAL] [INTERMEDIARY] Current evidence identifies Lyman Sherwood's birthplace as Hoosick, Rensselaer County, New York, but his place of birth within this county is unknown. [RETRIEVE] Lyman Sherwood birthplace New York`
  output: `[REL_RELEVANT] [SUP_FULL] [ANSWER] Rensselaer County [SOLVED]<|im_end|>`

## 9. query drift

- ID: `5ac39f7b554299218029dbe7`
- Question: Robert Earl Holding owned an oil company that was originally founded by who?
- Gold: `Harry F. Sinclair`
- Support titles: `Robert Holding, Sinclair Oil Corporation`
- A0 prediction: `Harry F. Sinclair`; retrievals: `2`
- A5 prediction: `William Grove`; retrievals: `2`

**A0 trajectory**

- step 0: query=`Robert Earl Holding owned an oil company that was originally founded by who?` support_hit=1 docs=['Robert Holding', 'Aghajari oil field', 'Ahvaz Field']
  output: `[INTERMEDIARY] Need evidence to answer the question. [RETRIEVE] Robert Earl Holding owned an oil company that was originally founded by who?<|im_end|>`
- step 1: query=`Sinclair Oil Corporation founder` support_hit=1 docs=['Sinclair Oil Corporation', 'Mathew Sinclair', 'Francis deSouza']
  output: `[INTERMEDIARY] Evidence identifies Robert Holding as owner of Sinclair Oil Corporation but does not specify founder of Sinclair Oil Corporation. [RETRIEVE] Sinclair Oil Corporation founder<|im_end|>`
  output: `[ANSWER] Harry F. Sinclair [SOLVED]<|im_end|>`

**A5 trajectory**

- step 0: query=`Robert Earl Holding owned oil company that was originally founded by who` support_hit=1 docs=['Robert Holding', 'Aghajari oil field', 'Skelly Oil']
  output: `[INTERMEDIARY] Need evidence to answer the question. [RETRIEVE] Robert Earl Holding owned oil company that was originally founded by who<|im_end|>`
- step 1: query=`Robert Holding original oil company` support_hit=0 docs=['Carabobo Field', '101 Ranch Oil Company', 'Rag Sefid oil field']
  output: `[REL_RELEVANT] [SUP_PARTIAL] [INTERMEDIARY] Current evidence identifies Robert Holding as the owner of Sinclair Oil Corporation, but does not specify which oil company he originally owned before Sinclair. [RETRIEVE] Robert Holding original `
  output: `[REL_RELEVANT] [SUP_FULL] [ANSWER] William Grove [SOLVED]<|im_end|>`

## 10. query drift

- ID: `5a7331de5542994cef4bc4a8`
- Question: If the Charhki  Dadri crash was less dangerous than the Tenerife airport disaster, which occured firat?
- Gold: `On March 27, 1977, two Boeing 747 passenger jets, KLM Flight 4805 and Pan Am Flight 1736, collided on the runway at Los Rodeos Airport (now Tenerife North Airport)`
- Support titles: `Charkhi Dadri mid-air collision, Tenerife airport disaster`
- A0 prediction: `1977`; retrievals: `2`
- A5 prediction: `1977 in aviation`; retrievals: `2`

**A0 trajectory**

- step 0: query=`If the Charhki Dadri crash was less dangerous than the Tenerife airport disaster, which occured firat?` support_hit=2 docs=['Charkhi Dadri mid-air collision', 'Tenerife airport disaster', 'International Tenerife Memorial March 27, 1977']
  output: `[INTERMEDIARY] Need evidence to answer the question. [RETRIEVE] If the Charhki Dadri crash was less dangerous than the Tenerife airport disaster, which occured firat?<|im_end|>`
- step 1: query=`Tenerife airport disaster date` support_hit=0 docs=['1977 in aviation', 'Tenerife–South Airport', 'Tenerife Airport']
  output: `[INTERMEDIARY] Evidence identifies Charkhi Dadri as the most deadly mid-air collision but does not specify when it happened relative to Tenerife airport disaster; need date of Tenerife airport disaster. [RETRIEVE] Tenerife airport disaster `
  output: `[ANSWER] 1977 [SOLVED]<|im_end|>`

**A5 trajectory**

- step 0: query=`If Charhki Dadri crash was less dangerous than Tenerife airport disaster which` support_hit=2 docs=['Charkhi Dadri mid-air collision', 'Tenerife airport disaster', '1938 Jersey Airport disaster']
  output: `[INTERMEDIARY] Need evidence to answer the question. [RETRIEVE] If Charhki Dadri crash was less dangerous than Tenerife airport disaster which<|im_end|>`
- step 1: query=`Charhki Dadri mid-air collision compared Tenerife airport disaster` support_hit=0 docs=['1977 in aviation', 'International Tenerife Memorial March 27, 1977', 'Tenerife–South Airport']
  output: `[REL_RELEVANT] [SUP_PARTIAL] [INTERMEDIARY] Current evidence identifies the Tenerife airport disaster as occurring earlier, but we need to confirm whether the Charhki Dadri crash was indeed less dangerous. [RETRIEVE] Charhki Dadri mid-air c`
  output: `[REL_RELEVANT] [SUP_FULL] [ANSWER] 1977 in aviation [SOLVED]<|im_end|>`

## 11. 补充样本

- ID: `5add1d575542992c1e3a2540`
- Question: What nationality was Oliver Reed's character in the film Royal Flash?
- Gold: `Prussian`
- Support titles: `Otto von Bismarck, Royal Flash (film)`
- A0 prediction: `English`; retrievals: `1`
- A5 prediction: `English`; retrievals: `1`

**A0 trajectory**

- step 0: query=`What nationality was Oliver Reed's character in the film Royal Flash?` support_hit=1 docs=['Royal Flash (film)', 'Ivan Dragomiloff', 'Royal Flash']
  output: `[INTERMEDIARY] Need evidence to answer the question. [RETRIEVE] What nationality was Oliver Reed's character in the film Royal Flash?<|im_end|>`
  output: `[ANSWER] English [SOLVED]<|im_end|>`

**A5 trajectory**

- step 0: query=`What nationality was Oliver Reed's character in film Royal Flash` support_hit=1 docs=['Royal Flash (film)', 'Ivan Dragomiloff', 'Oliver Reed']
  output: `[INTERMEDIARY] Need evidence to answer the question. [RETRIEVE] What nationality was Oliver Reed's character in film Royal Flash<|im_end|>`
  output: `[REL_RELEVANT] [SUP_FULL] [ANSWER] English [SOLVED]<|im_end|>`

## 12. 补充样本

- ID: `5ac55ea55542993e66e82377`
- Question: Pacific Mozart Ensemble performed which German composer's Der Lindberghflug in 2002?
- Gold: `Kurt Julian Weill`
- Support titles: `Kurt Weill, Pacific Mozart Ensemble`
- A0 prediction: `Hermann Goetz`; retrievals: `1`
- A5 prediction: `Hermann Goetz`; retrievals: `1`

**A0 trajectory**

- step 0: query=`Pacific Mozart Ensemble performed which German composer's Der Lindberghflug in 2002?` support_hit=1 docs=['Pacific Mozart Ensemble', 'Der Widerspänstigen Zähmung', 'The Flight Across the Ocean']
  output: `[INTERMEDIARY] Need evidence to answer the question. [RETRIEVE] Pacific Mozart Ensemble performed which German composer's Der Lindberghflug in 2002?<|im_end|>`
  output: `[ANSWER] Hermann Goetz [SOLVED]<|im_end|>`

**A5 trajectory**

- step 0: query=`Pacific Mozart Ensemble performed which German composer's Der Lindberghflug in 2002` support_hit=1 docs=['Pacific Mozart Ensemble', 'Der Widerspänstigen Zähmung', 'The Flight Across the Ocean']
  output: `[INTERMEDIARY] Need evidence to answer the question. [RETRIEVE] Pacific Mozart Ensemble performed which German composer's Der Lindberghflug in 2002<|im_end|>`
  output: `[REL_RELEVANT] [SUP_FULL] [ANSWER] Hermann Goetz [SOLVED]<|im_end|>`
