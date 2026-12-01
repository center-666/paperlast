# Ji 等 2026 全文获取记录

审计日期：2026-12-01（Asia/Shanghai）

目标文献为 Hanqi Ji, Linlin Li, Zhuyuan Li, Steven X. Ding, and Ying Yang, “A time-varying orthogonal projection system-based approach for attack detection in uncertain CPSs,” *Automatica*, vol. 190, article 113094, 2026, DOI 10.1016/j.automatica.2026.113094。

## 可核验证据

- Crossref 元数据确认题名、作者、卷期和文章号，并列出 Elsevier 文本挖掘接口 `https://api.elsevier.com/content/article/PII:S0005109826002785?httpAccept=text/plain` 与 XML 版本。这些元数据不含论文摘要、公式或定理全文。
- ScienceDirect 文章页的公开预览只提供摘要和引言贡献概述。直接请求 PDF 返回 HTTP 403。
- Unpaywall 返回 `is_oa=false`、`has_repository_copy=false`，无可用开放全文位置。OpenAlex 也将文章标记为非开放获取且没有仓储全文位置。
- 按 DOI 和题名查询本机 Zotero SQLite 只读数据库，没有对应文献条目。检索 Zotero storage 文件名也没有发现该论文的 PDF。
- Crossref 提供的 Elsevier TDM 文本接口本次返回 HTTP 429 `RATE_LIMIT_EXCEEDED`。未得到可读取的全文响应。

## 可安全引用的内容范围

公开摘要与引言预览将该文描述为面向不确定 CPS 的时变正交投影攻击检测方法，涉及有限区间输入输出重构残差、基于 gap metric 的自适应阈值，以及周期、按需和移动窗口处理。本文正文仅按这个可见范围概述其问题设置。

现有材料没有公式号、定理条件、量词和具体投影映射，因而不能判断其结论是否覆盖固定四态编码下的相邻转移极大极小问题。正文不作定理不重合或优先权结论。完成逐式对照需要取得作者稿或出版版全文。
