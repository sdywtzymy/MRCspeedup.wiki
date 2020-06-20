Welcome to the MRCspeedup wiki!

### 2020.6.20

[和nn.DataParallel说再见](https://zhuanlan.zhihu.com/p/95700549)

[Pytorch中多GPU训练指北
前言](https://www.cnblogs.com/jfdwd/p/11196439.html)

***

### 2020.6.18

### Model Acceleration



***

### 2020.6.17

[PyTorch Out of memory!](https://pytorch.org/docs/stable/notes/faq.html)

**[Transformer EXAMPLES](https://github.com/huggingface/transformers/tree/master/examples)**

[Transformer learning warmup](https://huggingface.co/transformers/main_classes/optimizer_schedules.html?highlight=get_linear_schedule_with_warmup#transformers.get_linear_schedule_with_warmup)

[What does learning warm up mean](https://stackoverflow.com/questions/55933867/what-does-learning-rate-warm-up-mean)

[How to compute precision, recall, accuracy and f1-score for the multiclass case with scikit learn?](https://stackoverflow.com/questions/31421413/how-to-compute-precision-recall-accuracy-and-f1-score-for-the-multiclass-case)

[Training Neural Nets on Larger Batches: Practical Tips for 1-GPU, Multi-GPU & Distributed setups](https://medium.com/huggingface/training-larger-batches-practical-tips-on-1-gpu-multi-gpu-distributed-setups-ec88c3e51255)

[Bert Config](https://huggingface.co/transformers/model_doc/bert.html?highlight=bertforquestionanswering#transformers.BertConfig)

[SWAG: A Large-Scale Adversarial Dataset for Grounded Commonsense Inference](https://arxiv.org/pdf/1808.05326.pdf)

[SWAG NLP Dataset Kaggle](https://www.kaggle.com/jeromeblanchet/swag-nlp-dataset?select=train.csv)

解决BUG：RuntimeError: shape '[-1, 512]' is invalid for input of size 8

> labels 和 使用的Bert模型不匹配

解决BUG： Cuda run out of memory

> 使用 model = torch.nn.DataParallel(model) 以及较小的batch_size

***

### 2020.6.16

在Bert中使用多个SEP有效么？    
> 目前是**无效**的

> [CLS]  [SEP]  [SEP]  [SEP]    
> [issue1](https://github.com/huggingface/transformers/issues/65)   
> [issue2](https://github.com/google-research/bert/issues/489)   
> [codes](https://github.com/google-research/bert/blob/ffbda2a1aafe530525212d13194cc84d92ed0313/run_classifier.py#L433)

[What is warmup in training process](https://datascience.stackexchange.com/questions/55991/in-the-context-of-deep-learning-what-is-training-warmup-steps)

[What is warmup 2 (better)](https://stackoverflow.com/questions/55933867/what-does-learning-rate-warm-up-mean)

[WSC Wiki](https://zh.wikipedia.org/wiki/%E5%A8%81%E8%AF%BA%E6%A0%BC%E6%8B%89%E5%BE%B7%E6%A8%A1%E5%BC%8F%E6%8C%91%E6%88%98)

[https://arxiv.org/abs/1905.06290](https://arxiv.org/abs/1905.06290)

[What are input_ids, attention_masks, token_type_ids, position_ids and their usages in Transformer](https://huggingface.co/transformers/glossary.html#attention-mask)

[NLP常见任务](https://www.cnblogs.com/databingo/p/10182663.html)

Several great Transformer tutorials:
> [1 colab](https://colab.research.google.com/drive/1pTuQhug6Dhl9XalKB0zUGf4FIdYFlpcX#scrollTo=GLs72DuMODJO)

> [2 webpage](https://towardsdatascience.com/bert-for-dummies-step-by-step-tutorial-fb90890ffe03)

> [3 colab](https://colab.research.google.com/drive/1uSlWtJdZmLrI3FCNIlUHFxwAJiSu2J0-#scrollTo=9wpCLgVCkki5)

> [4 Transformer BERT](https://huggingface.co/transformers/model_doc/bert.html#bertformultiplechoice)

> [a Chinese version of tutorial](https://www.cnblogs.com/dogecheng/p/11911909.html)

***

### 2020.6.7 - 2020.6.12

BERT的基本思路总结

[BERT系列（三）-- BERT在阅读理解与问答上应用](https://cloud.tencent.com/developer/article/1465005)

[干货 | BERT fine-tune 终极实践教程](https://www.infoq.cn/article/eu8*Iv4rmQwexoH7skEH)

[](https://github.com/brightmart/sentiment_analysis_fine_grain/blob/master/run_classifier_multi_labels_bert.py)

[](https://github.com/google-research/bert/issues/95)

[AI Challenger 2018 观点型问题阅读理解 复赛第8名 解决方案](https://github.com/yuhaitao1994/AIchallenger2018_MachineReadingComprehension)

[Rank2 solution (no-BERT) for 2019 Language and Intelligence Challenge - DuReader2.0 Machine Reading Comprehension.lic2019-dureader2.0-rank2](https://github.com/SunnyMarkLiu/lic2019-dureader2.0-rank2)

[codes for ai challenger 2018 machine reading comprehension ](https://github.com/antdlx/aic18_rc)

[transformers pretrained model](https://huggingface.co/transformers/pretrained_models.html)

[PyTorch Pretrained BERT: The Big & Extending Repository of pretrained Transformers](https://pypi.org/project/pytorch-pretrained-bert/)

[transformers BERT](https://huggingface.co/transformers/model_doc/bert.html?highlight=bertforquestionanswering#transformers.BertForQuestionAnswering)





***

### 2020.6.5

**Bert Tutorial**

[BERT for dummies — Step by Step Tutorial](https://towardsdatascience.com/bert-for-dummies-step-by-step-tutorial-fb90890ffe03)     

[BERT Explained: A Complete Guide with Theory and Tutorial](https://towardsml.com/2019/09/17/bert-explained-a-complete-guide-with-theory-and-tutorial/)     

[A Visual Guide to Using BERT for the First Time](http://jalammar.github.io/a-visual-guide-to-using-bert-for-the-first-time/)     

[BERT Document Classification Tutorial with Code](https://www.youtube.com/watch?v=_eSGWNqKeeY)      

**A GOOD BERT tutorial:**

<https://www.youtube.com/channel/UCoRX98PLOsaN8PtekB9kWrw>

**Jay Lammar's Blog**

<http://jalammar.github.io/>

**Sequence Model**

<https://www.coursera.org/learn/nlp-sequence-models?#syllabus>

***

### 2020.6.4

[Bert+DRCD的一个例子](https://github.com/colinsongf/BERT_Chinese_MRC_drcd) 

做ppt准备周六的汇报
    

***

### 2020.6.3

**AI Challenger 代码**    
[AI Challenger 2018 阅读理解赛道代码分享](https://github.com/renjunxiang/oqmrc_2018)    


### 部分模型

[BERT](https://github.com/google-research/bert)      

[Chinese BERT wwm](https://github.com/ymcui/Chinese-BERT-wwm)    
[他们也提供了一个模型蒸馏](https://github.com/airaria/TextBrewer)

[ERNIE Github](https://github.com/PaddlePaddle/ERNIE)  
[ERNIE](https://www.paddlepaddle.org.cn/ernie)        
[ERNIE 模型蒸馏](https://github.com/PaddlePaddle/ERNIE/blob/develop/distill/README.md)     

[Du Reader](https://github.com/baidu/DuReader)     

[PaddleMRC](https://github.com/PaddlePaddle/models/tree/release/1.7/PaddleNLP/machine_reading_comprehension)        

### Kaggle 部分可能有关联的数据集合集     
(基本没有关于 观点型MRC的)    

[Yet Another Chinese News Dataset](https://www.kaggle.com/ceshine/yet-another-chinese-news-dataset)     
包含新闻的标题+内容+图片+url，包含简体中文和繁体中文      
～140k条信息     

[新闻联播(Chinese official daily news)](https://www.kaggle.com/noxmoon/chinese-official-daily-news-since-2016)     
包含新闻的时间+分类（国内/国际etc）+标题+内容，简体中文     
～20k条信息    

[Douban Movie Short Comments Dataset](https://www.kaggle.com/utmhikari/doubanmovieshortcomments)    
包含电影名英文+电影片中文+评论时间+用户名+评分+评价+点赞数，简体中文     
～1.963m条信息    

[ChineseMedicalCollection](https://www.kaggle.com/naturebalance/chinesemedicalcollection?select=nameList.txt)      
包含中文古典医药书籍名称（只有名字）     
～700条信息     

[Pre-trained BERT, including scripts](https://www.kaggle.com/supertaz/pretrained-bert-including-scripts)     
The latest pre-trained BERT models, along with the latest code repo     
(include BERT-Base, Chinese)          

[Chinese Song Lyrics](https://www.kaggle.com/jyesawtellrickson/chinese-song-lyrics)     
包含歌词+歌名+歌手+url，简体中文      
~3k首歌曲     

[Social Network Fake Account Dataset](https://www.kaggle.com/bitandatom/social-network-fake-account-dataset?select=readme.txt)         
看起来实际上是对微博机器人账户的统计     
～108k条收据

[Dou ban Movie short comments (10377Movies)](https://www.kaggle.com/liujt14/dou-ban-movie-short-comments-10377movies)     
包含电影名+评分+用户名+评论时间+用户评论，简体中文
～10m条数据

[WSDM - Fake News Classification](https://www.kaggle.com/wsdmcup/wsdm-fake-news-classification?select=train.csv)      
包含新闻+辟谣+新闻英文翻译+新闻英文辟谣，简体中文     
～70k新闻，140k条辟谣     

[The National University of Singapore SMS Corpus](https://www.kaggle.com/rtatman/the-national-university-of-singapore-sms-corpus?select=smsCorpus_zh_2015.03.09.json)    
A corpus of more than 67,000 SMS messages in Singapore English & Mandarin    
31,465 条中文短信     

 
***

### 2020.6.2    

**观点型MRC Article**    
[AI Challenger 2018 进行时](http://www.52nlp.cn/ai-challenger-2018-%e8%bf%9b%e8%a1%8c%e6%97%b6#more-10482)    
[AI Challenger 2018 文本挖掘类竞赛相关解决方案及代码汇总](http://www.52nlp.cn/ai-challenger-2018-%e6%96%87%e6%9c%ac%e6%8c%96%e6%8e%98%e7%b1%bb%e7%ab%9e%e8%b5%9b%e7%9b%b8%e5%85%b3%e8%a7%a3%e5%86%b3%e6%96%b9%e6%a1%88%e5%8f%8a%e4%bb%a3%e7%a0%81%e6%b1%87%e6%80%bb#more-10998)    
[Notice: AI challenger 似乎是个不错的比赛，但是官网https://challenger.ai/打不开]    
[但它的Github仍可以访问]    
[AI Challenger 2018 Github](https://github.com/AIChallenger/AI_Challenger_2018)   
[AI Challenger 2017 Github](https://github.com/AIChallenger/AI_Challenger_2017)    
(不过目前还没搞清楚数据集在哪儿)     
[某只参赛队伍的代码 Github](https://github.com/foamliu/Reading-Comprehension)    
[情感颗粒赛道冠军ppt](https://mp.weixin.qq.com/s/W0PhbE8149nD3Venmy33tw)     
因为目前官网完全无法访问，所以感觉想找参赛者的源代码会比较困难       

**Other Articles**     
[Abductive Natural Language Inference (aNLI)](https://leaderboard.allenai.org/)    
[NLP领域的阅读理解模型实际上是语义匹配还是词之间的匹配？](https://www.zhihu.com/question/389751777/answer/1178537636)    
[Assessing the Benchmarking Capacity ofMachine Reading Comprehension Datasets AAAI 2020](https://penzant.net/files/aaai20.pdf)   
[Dr.Saku主页](https://penzant.net/)   
一组关于MRC的入门文章，看起来还不错    
[1.语言模型](https://www.cnblogs.com/huangyc/p/9861453.html)    
[2. Attention Is All You Need（Transformer）算法原理解析](https://www.cnblogs.com/huangyc/p/9813907.html)    
[Attention Is All You Need](https://arxiv.org/pdf/1706.03762.pdf)    
[3. ELMo算法原理解析](https://www.cnblogs.com/huangyc/p/9860430.html)    
[seq2seq序列到序列模型](https://www.jianshu.com/p/b2b95f945a98)    
**[ELMo原理解析及简单上手使用](https://zhuanlan.zhihu.com/p/51679783)**    
[4. OpenAI GPT算法原理解析](https://www.cnblogs.com/huangyc/p/9860181.html)    
[5. BERT算法原理解析](https://www.cnblogs.com/huangyc/p/9898852.html)    
[BERT模型学习与分析](https://www.jianshu.com/p/160c4800b9b5)     


***

### 2020.6.1    

**格式转换2.0**  
在之前的基础上，将多个相同句子的标注尽可能合为一个  

源文件样式 ： 同上    

转换后样式：    

    我 们 藏 有 一 册 １ ９ ４ ５ 年 ６ 月 油 印 的 《 北 京 文 物 保 存 保 管 状 态 之 调 查 报 告 》 ， 调 查 范 围 涉 及 故 宫 、 历 博 、 古 研 所 、 北 大 清 华 图 书 馆 、 北 图 、 日 伪 资 料 库 等 二 十 几 家 ， 言 及 文 物 二 十 万 件 以 上 ， 洋 洋 三 万 余 言 ， 是 珍 贵 的 北 京 史 料 。    
    +    
    O O O O O O O O O O O O O O O O O B-NS I-NS O O O O O O O O O O O O O O O O O O O O O B-NS I-NS O B-NS I-NS O B-NT I-NT I-NT O B-NS I-NS I-NS I-NS I-NS I-NS I-NS O B-NS I-NS O B-NS O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O B-NS I-NS O O O    

文件位置：/home/ymy/workspace/convert_json_to_text/zh_msra_sequence/    
代码位置：/home/ymy/workspace/convert_json_to_text/convert.py
Usage：./convert.py

**Chinese MRC dataset**    

[DuReader：百度大规模的中文机器阅读理解数据集](https://zhuanlan.zhihu.com/p/36415104)    
[DuReader](https://ai.baidu.com/broad/subordinate?dataset=dureader)    
[DuReader Github](https://github.com/baidu/DuReader)    

[DRCD: a Chinese Machine Reading Comprehension Dataset](https://arxiv.org/abs/1806.00920)    
[DRCD Github](https://github.com/DRCKnowledgeTeam/DRCD)    

[C3 Multiple-Choice Chinese Machine Reading Comprehension Dataset](https://dataset.org/c3/)    

[CMRC 2017](https://hfl-rc.github.io/cmrc2017/)    
[CMRC 2017 Github](https://github.com/ymcui/cmrc2017)

[CMRC 2018](https://hfl-rc.github.io/cmrc2018/)    
[CMRC 2018 Github](https://github.com/ymcui/cmrc2018)    

[CMRC 2019](https://hfl-rc.github.io/cmrc2019/)    
[CMRC 2019 Github](https://github.com/ymcui/cmrc2019)    

***

### 2020.5.29  

**Introduction Article**  

[后Bert时代的阅读理解](https://zhuanlan.zhihu.com/p/68893946)  
[两种阅读理解模型框架的概要介绍](https://www.jiqizhixin.com/articles/2016-12-20-2)   
[深度学习解决机器阅读理解任务的研究进展](https://zhuanlan.zhihu.com/p/22671467)   
[SQuAD阅读理解模型总结](https://blog.csdn.net/lrt366/article/details/81057864)   
[Sogou Machine Reading Comprehension Toolkit](https://github.com/sogou/SogouMRCToolkit)  
[CMRC 2018](https://hfl-rc.github.io/cmrc2018/)   
[Microsoft MRC](https://www.microsoft.com/en-us/research/project/machine-reading-comprehension/)   
**[Investigating the Machine Reading Comprehension Problem with Deep Learning](https://towardsdatascience.com/investigating-the-machine-reading-comprehension-problem-with-deep-learning-af850dbec4c0)**  
[GloVe: Global Vectors for Word Representation](https://nlp.stanford.edu/projects/glove/)   

**一个格式转换的任务： 将已标注好的json文件转换为sentence文件+label文件**    

源文件样式：  

    "context": "我 们 藏 有 一 册 １ ９ ４ ５ 年 ６ 月 油 印 的 >《 北 京 文 物 保 存 保 管 状 态 之 调 查 报 告 》 ， 调 查 范 围 涉 及 故 宫 、 历 博 、 古 研 所 、 北 大 清 华 图 书 馆 、 北 >图 、 日 伪 资 料 库 等 二 十 几 家 ， 言 及 文 物 二 十 万 件 以 上 ， 洋 洋 三 万 余 言 ， 是 珍 贵 的 北 京 史 料 。",
    "end_position": [
      18,
      41,
      44,
      56,
      59,
      61,
      95
    ],
    "entity_label": "NS",
    "impossible": false,
    "qas_id": "3.1",
    "query": "按照地理位置划分的国家,城市,乡镇,大洲",
    "span_position": [
      "17;18",
      "40;41",
      "43;44",
      "50;56",
      "58;59",
      "61;61",
      "94;95"
    ],
    "start_position": [
      40,
      43,
      50,
      58,
      61,
      94
    ]
    "context": "我 们 藏 有 一 册 １ ９ ４ ５ 年 ６ 月 油 印 的 >《 北 京 文 物 保 存 保 管 状 态 之 调 查 报 告 》 ， 调 查 范 围 涉 及 故 宫 、 历 博 、 古 研 所 、 北 大 清 华 图 书 馆 、 北 >图 、 日 伪 资 料 库 等 二 十 几 家 ， 言 及 文 物 二 十 万 件 以 上 ， 洋 洋 三 万 余 言 ， 是 珍 贵 的 北 京 史 料 。",
    "end_position": [],
    "entity_label": "NR",
    "impossible": true,
    "qas_id": "3.2",
    "query": "人名和虚构的人物形象",
    "span_position": [],
    "start_position": []
    "context": "我 们 藏 有 一 册 １ ９ ４ ５ 年 ６ 月 油 印 的 >《 北 京 文 物 保 存 保 管 状 态 之 调 查 报 告 》 ， 调 查 范 围 涉 及 故 宫 、 历 博 、 古 研 所 、 北 大 清 华 图 书 馆 、 北 >图 、 日 伪 资 料 库 等 二 十 几 家 ， 言 及 文 物 二 十 万 件 以 上 ， 洋 洋 三 万 余 言 ， 是 珍 贵 的 北 京 史 料 。",
    "end_position": [
      48
    ],
    "entity_label": "NT",
    "impossible": false,
    "qas_id": "3.3",
    "query": "组织包括公司,政府党派,学校,新闻机构",
    "span_position": [
      "46;48"
    ],
    "start_position": [
      46
    ]
   
转换后样式：    

    我 们 藏 有 一 册 １ ９ ４ ５ 年 ６ 月 油 印 的 《 北 京 文 物 保 存 保 管 状 态 之 调 查 报 告 》 ， 调 查 范 围 涉 及 故 宫 、 >历 博 、 古 研 所 、 北 大 清 华 图 书 馆 、 北 图 、 日 伪 资 料 库 等 二 十 几 家 ， 言 及 文 物 二 十 万 件 以 上 ， 洋 洋 三 >万 余 言 ， 是 珍 贵 的 北 京 史 料 。    
    我 们 藏 有 一 册 １ ９ ４ ５ 年 ６ 月 油 印 的 《 北 京 文 物 保 存 保 管 状 态 之 调 查 报 告 》 ， 调 查 范 围 涉 及 故 宫 、 >历 博 、 古 研 所 、 北 大 清 华 图 书 馆 、 北 图 、 日 伪 资 料 库 等 二 十 几 家 ， 言 及 文 物 二 十 万 件 以 上 ， 洋 洋 三 >万 余 言 ， 是 珍 贵 的 北 京 史 料 。    
    我 们 藏 有 一 册 １ ９ ４ ５ 年 ６ 月 油 印 的 《 北 京 文 物 保 存 保 管 状 态 之 调 查 报 告 》 ， 调 查 范 围 涉 及 故 宫 、 >历 博 、 古 研 所 、 北 大 清 华 图 书 馆 、 北 图 、 日 伪 资 料 库 等 二 十 几 家 ， 言 及 文 物 二 十 万 件 以 上 ， 洋 洋 三 >万 余 言 ， 是 珍 贵 的 北 京 史 料 。     
    +    
    O O O O O O O O O O O O O O O O O B-NS I-NS O O O O O O O O O O O O O O O O O O O O O B-NS I-NS O B-NS I-NS O O O O O B-NS I-NS I-NS I-NS I-NS I-NS I-NS O B-NS I-NS O B-NS O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O B-NS I-NS O O O    
    O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O    
    O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O B-NT I-NT I-NT O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O    
  
文件位置：/home/ymy/workspace/convert_json_to_text/zh_msra_sequence/    
代码位置：/home/ymy/workspace/convert_json_to_text/convert.1.py
Usage：./convert.1.py

***