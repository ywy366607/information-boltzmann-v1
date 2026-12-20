# Lifecore 源语言

编写身体、重读身体和修改身体走同一条语义路径。UTF-8 源码和程序生成的语法都经 `compile_form` 进入同一种 D_exec `Term`。运行中的定义可以读取另一条定义的闭包，取得其中实际执行的程序项，构造候选，执行候选，再返回带原版本的编辑。编辑器与它编辑的定义属于同一个空间。

## 执行与修改

设 `P` 是已发布的定义版本，`t` 是语言中的项，`b` 是计算预算。

```text
eval(P, t, b) → value | edit(name, sourceVersion, closure) | request(port, payload, continuation)
```

编辑值可以传递、暂存和比较。一次提交执行将编辑作为结果交回时，运行时检查源版本并发布。历史版本继续可调用。程序用 `stage` 得到原闭包和候选闭包，可以在相同输入下运行两者，再用语言里的条件决定交回哪种结果。

对外请求产出带去向、内容与后续计算的记录。宿主交回与票据及端口匹配的事件后，原先的 D_exec 续体继续执行。回执身份的登记、产生的新请求和定义版本的发布处于同一数据库事务。两次递送同一事件返回同一结算。`--preview` 只求值并呈现结果，发布和开立请求均由提交执行完成。

SQLite 按需读取确切的历史版本和可恢复续体。消息发送和来源认证由宿主承担。运行时预算以解释器步数及原语调用次数计，张量规模由接入这些原语的宿主约束。

## 语言形式

| 构造 | 语义 |
| --- | --- |
| `fn`、`let`、应用、`if` | 闭包、词法绑定、函数应用、分支。参数可写作 `(x scalar)`，也可使用 `tensor`、`product`、`arrow` 输入合同。 |
| `pair`、`first`、`second`、`fold` | 乘积、投影和有界循环。循环步接收一对累加器和元素。 |
| `quote`、`quasiquote`、`unquote`、`splice` | 将语法当作数据读取、构造和组合。 |
| `compile`、`run`、`literal` | 从语法产生执行项，在同一个解释器中运行封闭代码，或把一个值封装成常量项。 |
| `read`、`body`、`fields`、`replace-node`、`substitute`、`with-body` | 读取实际闭包与程序项，遍历结构、替换子项、进行避免捕获的替换，构造保留词法环境的新闭包。 |
| `head`、`version`、`define`、`replace`、`stage` | 取得明确版本、生成定义与修改、取得可运行的前后闭包。 |
| `origin`、`evidence` | 重读产生定义的可执行程序项、参与的版本以及已结算回执。证据的后来复用也保留原事件身份。 |
| `request`、`prim` | 产生外部请求，或调用已登记的本地原语。 |

## 独立运行

在项目根目录使用包含 PyTorch 的项目 Python。

```powershell
New-Item -ItemType Directory -Force scratch/lifecore_language
python -m scripts.run_lifecore_language --state scratch/lifecore_language/example.sqlite run docs/information_boltzmann/examples/reflective_revision.life
python -m scripts.run_lifecore_language --state scratch/lifecore_language/example.sqlite eval '((head "learn") (record "route" "ask" "question" "Where can I check this?"))'
```

第二条命令给出请求票据。将宿主收到的证据保存为 `receipt.json`，用票据、事件 ID 和端口恢复。

```powershell
python -m scripts.run_lifecore_language --state scratch/lifecore_language/example.sqlite receive TICKET reading:1 reading receipt.json
python -m scripts.run_lifecore_language --state scratch/lifecore_language/example.sqlite history learn
```

示例的第一份回执可用下面的对照数据重现。它检验重启后编辑器能否改写自己所在的定义，以及新版本能否承担下一次编辑。

```json
{"target":"learn","mode":"use-input","field":"route","key":"have-evidence","payload-field":"evidence"}
```

另一份示例 [gdn_association.life](examples/gdn_association.life) 在这门语言中写出项目原有 GDN 终端关联转移，调用已存在的张量原语。回归在相同输入下逐位比较原生定义与源码定义的读出、后继状态及误差，再用语言自身改写这份定义。测试还让源码直接编辑旧身体的原生关联闭包，并把结果交给旧身体已有的编译入口验证。

这一版实现了源码及反射、版本化装载、可暂存编辑、跨进程接续和张量表达。增量结构传播的完整编译、连续生命流中的自动结构发现，以及向现役身体发布学得的结构变化，需要在同一语义上进一步验证。示例中的回执和编辑规则是语言运行的可复现输入。
