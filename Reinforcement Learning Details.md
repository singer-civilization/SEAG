# Supplementary Reproducibility Details for SAGE's Reinforcement-Learning Seed Generator

## 1. Purpose and scope

This document specifies the reinforcement-learning (RL) component used by SAGE to discover execution-time-qualified seed queries. It supplements Section III of the paper with the Markov decision process, state/action encoding, validity masks, Actor–Critic updates, exploration strategy, local-space planner, scheduler, reward parameters, training budget, and pseudocode requested by the reviewer.

The scope is deliberately narrower than that of a general SQL generator:

- The RL component generates **read-only SELECT queries only**.
- Its output is a set of executable seed queries whose measured runtimes fall in, or approach, a user-specified target interval.
- It never emits a non-SELECT statement.
- Diagnostic labels and the final workload are produced by the later expansion and validation stages; the RL component supplies execution-grounded seeds rather than final labeled samples.

Accordingly, every grammar, reward, example, and algorithm below is restricted to SELECT slow-query seed discovery.

## 2. Problem formulation

Let $D$ be the target database instance, $G=(\mathcal{T},\mathcal{E})$ its schema graph, and $[t_{\mathrm{lo}},t_{\mathrm{hi}}]$ the desired runtime interval. A vertex in $\mathcal{T}$ is a table and an edge in $\mathcal{E}$ is an allowed schema join. Given a requested seed count $N_{\mathrm{seed}}$, the RL component returns

$$
\mathcal{S}=\{q_1,\ldots,q_{N_{\mathrm{seed}}}\},
$$

where every $q_i$ is a syntactically and semantically valid SELECT query executable on $D$. A seed is runtime-qualified when

$$
t_{\mathrm{lo}}\le r(q_i)\le t_{\mathrm{hi}},
$$

where $r(q_i)$ is measured by executing $q_i$ on $D$. Runtime cannot be inferred reliably from SQL text because it depends on data distribution, indexes, physical design, optimizer decisions, and hardware. SAGE therefore treats real DBMS measurements as environment feedback.

### 2.1 Local Markov decision processes

The planner in Section 3 decomposes $G$ into local action spaces $\mathcal{L}=\{L_1,\ldots,L_K\}$. Each local space defines an independent finite-horizon Markov decision process

$$
\mathcal{M}_{k}=(\mathcal{S}_{k},\mathcal{A}_{k},P_k,R_k).
$$

A state is a partially constructed query, an action appends one valid SQL decision, the transition is deterministic query construction, and the reward combines intermediate part-SQL feedback with a terminal DBMS-execution score. An episode starts from an empty query and ends when the agent chooses EOF, reaches the maximum sequence length, enters a state with no legal action, or triggers the statement timeout.

## 3. Local action-space planner

A single vocabulary over a complete schema is unnecessarily large and makes runtime-qualified queries extremely sparse. SAGE first constructs bounded query families from the schema graph. The implementation uses three families:

1. **Single-table spaces:** filtering, projection, aggregation, grouping, and ordering over one table.
2. **Two-table spaces:** one permitted join edge plus the clauses above.
3. **Three-table chain spaces:** two adjacent permitted join edges, forming a chain rather than an unrestricted three-table Cartesian product.

For local space $L_k$, the planner stores:

- the permitted table set $\mathcal{T}_k$;
- the permitted join edges $\mathcal{E}_k$;
- visible columns and their data types;
- aggregation-compatible and ordering-compatible columns;
- allowed clause templates; and
- literal candidates sampled from the participating columns.

Reversed paths and equivalent table sets are canonicalized so that the planner does not create duplicate tasks. The planner never adds a Cartesian-product action: a multi-table state can be reached only through an edge in $\mathcal{E}_k$.

### Algorithm 1: Local-space construction

~~~text
Input : schema graph G = (T, E), maximum join width Jmax = 3
Output: local spaces L

L <- empty set

for each table u in T:
    add CanonicalSpace(tables={u}, joins={}, family=SINGLE) to L

for each allowed join edge (u, v) in E:
    add CanonicalSpace(tables={u,v}, joins={(u,v)}, family=TWO_TABLE) to L

if Jmax >= 3:
    for each length-two simple path (u, v, w) in G:
        add CanonicalSpace(tables={u,v,w},
                           joins={(u,v),(v,w)},
                           family=THREE_TABLE_CHAIN) to L

for each local space Lk in L:
    bind visible columns, data types, valid functions, and literal pools
    construct Lk's grammar transitions and semantic action masks

remove canonical duplicates from L
return L
~~~

This decomposition changes more than search time. It increases the density of executable, runtime-relevant candidates within each task and prevents the learned policy from collapsing onto one easy table or join skeleton. The scheduler then preserves coverage across these query families.

## 4. State representation and exact encoding

At decision step $i$, the generated prefix is

$$
q_{1:i}=(a_1,a_2,\ldots,a_i).
$$

The RL state $s_i$ consists of this token/action sequence. It completely determines the current construction progress: selected tables, projection columns, predicates, join edges, grouping, aggregation, ordering, and whether the query can terminate. The environment additionally maintains a deterministic parser state derived from $q_{1:i}$. That parser state constructs the action mask but is not an independently learned label.

For local space $L_k$, let $\mathcal{V}_k$ be its vocabulary. Each action $a_i$ is encoded as

$$
x_i=\operatorname{OneHot}(a_i)\in\{0,1\}^{|\mathcal{V}_k|}.
$$

The ordered vectors $(x_1,\ldots,x_i)$ are passed to the Actor and Critic LSTMs. Vocabulary IDs are deterministic within a run and are constructed in this order: grammar symbols, functions, tables, columns, operators, literal candidates, and EOF. Since schema symbols differ across local spaces, the input and output dimensions are $|\mathcal{V}_k|$, not a schema-independent constant.

Sequences are padded only for batching. A binary padding mask excludes padding positions from the recurrent computation and loss. The maximum episode length is 64 actions. <!-- AUTHOR VERIFY: maximum sequence length -->

## 5. Action vocabulary and environment masks

### 5.1 Action categories

The SELECT-only vocabulary contains the following categories.

| Category | Representative actions |
|---|---|
| Clause/control symbols | SELECT, DISTINCT, FROM, JOIN, ON, WHERE, AND, OR, GROUP BY, HAVING, ORDER BY, ASC, DESC, EOF |
| Functions | COUNT, SUM, AVG, MIN, MAX |
| Schema symbols | tables and columns visible in $L_k$ |
| Predicate operators | =, <>, <, <=, >, >=, IN, BETWEEN, LIKE, IS NULL, and IS NOT NULL when type-compatible |
| Literal values | typed numeric, string, date/time, and Boolean candidates sampled from participating columns |
| Structural decisions | projection, permitted join edge, predicate conjunction, aggregation, grouping, ordering, nested SELECT, and termination |

Literal pools are bounded to 20 numeric/date candidates and 10 string candidates per eligible column. <!-- AUTHOR VERIFY: literal-pool sizes --> Values are sampled from the target database before training and cached, so value lookup does not alter the database during an episode.

### 5.2 Masked policy

The environment computes a mask $m_i(a)$ for every action:

$$
m_i(a)=
\begin{cases}
0, & a\text{ is legal at }s_i,\\
-\infty, & a\text{ is illegal at }s_i.
\end{cases}
$$

If $z_{\theta}(s_i)$ denotes the Actor logits, the policy is

$$
\pi_{\theta}(a\mid s_i)
=\operatorname{Softmax}\!\left(z_{\theta}(s_i)+m_i\right)_a.
$$

Illegal actions therefore have exactly zero probability and do not require rejection after sampling.

### 5.3 Syntactic constraints

The parser mask enforces the clause order and completion rules below.

~~~text
SELECT   -> [DISTINCT] projection_list FROM
FROM     -> table_ref [JOIN ...] [WHERE ...] [GROUP BY ...]
            [HAVING ...] [ORDER BY ...] EOF
JOIN     -> table_ref ON join_condition
WHERE    -> predicate [AND/OR predicate]*
GROUP BY -> group_column [, group_column]*
HAVING   -> aggregate_predicate [AND/OR aggregate_predicate]*
ORDER BY -> order_expression [ASC/DESC]
predicate -> column operator typed_literal
           | column operator (nested SELECT)
~~~

EOF is enabled only when the projection and FROM clauses are complete, all opened expressions and nested queries are closed, and no mandatory operand is missing.

### 5.4 Semantic constraints

The semantic mask removes actions that violate any of the following:

1. **Column ownership:** every referenced column belongs to a table visible in the current scope.
2. **Type compatibility:** comparison operators, literals, and functions match operand types.
3. **Join validity:** every join follows an edge in $\mathcal{E}_k$, uses compatible key types, and stays inside the local-space table set.
4. **Aggregation validity:** non-aggregated projected columns are consistent with GROUP BY; HAVING is enabled only for grouped or aggregated states.
5. **Ordering validity:** an ordering expression is visible in the query scope and orderable by the DBMS.
6. **Subquery validity:** a nested SELECT satisfies the same grammar and returns a type/arity compatible with the enclosing predicate.
7. **Structural bounds:** joins, predicates, nesting depth, and sequence length remain within $L_k$'s limits.

These masks eliminate most malformed candidates before DBMS execution. Residual DBMS errors, such as engine-specific coercion failures, terminate the episode with a negative reward and are logged.

## 6. Actor–Critic model and update rule

### 6.1 Networks

SAGE uses a one-step advantage Actor–Critic method. The Actor and Critic have separate parameters and each uses a one-layer LSTM with hidden size 128. <!-- AUTHOR VERIFY: layers and hidden size -->

The Actor maps the state sequence to masked action probabilities:

$$
z_{\theta}(s_i)=W_{\pi}h_i^{\pi}+b_{\pi},
\qquad
\pi_{\theta}(a\mid s_i)
=\operatorname{Softmax}\!\left(z_{\theta}(s_i)+m_i\right)_a.
$$

The Critic maps the state sequence to a scalar:

$$
V_{\phi}(s_i)=W_vh_i^v+b_v.
$$

The recurrent state preserves the ordered SQL prefix. Consequently, the Actor and Critic condition each decision on the joint prefix rather than treating tokens independently.

### 6.2 Temporal-difference update

Let $d_i=1$ for a terminal step and $0$ otherwise. With discount $\gamma_{\mathrm{RL}}$, the one-step target and TD advantage are

$$
y_i=r_i+\gamma_{\mathrm{RL}}(1-d_i)V_{\phi}(s_{i+1}),
$$

$$
\delta_i=y_i-V_{\phi}(s_i).
$$

The Critic minimizes

$$
\mathcal{L}_{V}(\phi)=\frac{1}{2B}\sum_{i=1}^{B}\delta_i^2.
$$

The Actor minimizes

$$
\mathcal{L}_{\pi}(\theta)
=-\frac{1}{B}\sum_{i=1}^{B}
\log\pi_{\theta}(a_i\mid s_i)\,
\operatorname{stopgrad}(\delta_i)
-\lambda_H\mathcal{H}\!\left(\pi_{\theta}(\cdot\mid s_i)\right).
$$

Here $\mathcal{H}$ is the entropy of the masked policy. Actor and Critic gradients are clipped to norm 5.0. <!-- AUTHOR VERIFY: clipping --> No target network or replay buffer is used; trajectories are on-policy.

### 6.3 Exploration and inference

During training, the next action is sampled from the masked categorical policy rather than always taking the largest logit. Entropy regularization prevents premature collapse. After training, seed collection uses greedy decoding:

$$
a_i=\arg\max_{a:m_i(a)=0}\pi_{\theta}(a\mid s_i).
$$

Duplicate completed queries are rejected, after which the next-highest legal action is explored. <!-- AUTHOR VERIFY: exploration and duplicate fallback --> This separates stochastic training exploration from deterministic collection for a fixed model, schema, database state, and random seed.

## 7. Complete-query reward

### 7.1 Target-window score

For executable query $q$, let $r(q)$ be its measured runtime, $[t_{\mathrm{lo}},t_{\mathrm{hi}}]$ the target interval, and $t_{\mathrm{to}}$ the statement timeout:

$$
S_{\mathrm{time}}(q)=
\begin{cases}
+R_{\mathrm{hit}}, & t_{\mathrm{lo}}\le r(q)\le t_{\mathrm{hi}},\\[3pt]
-\alpha\dfrac{t_{\mathrm{lo}}-r(q)}{t_{\mathrm{lo}}},
& r(q)<t_{\mathrm{lo}},\\[7pt]
-\beta\dfrac{r(q)-t_{\mathrm{hi}}}{t_{\mathrm{hi}}},
& t_{\mathrm{hi}}<r(q)\le t_{\mathrm{to}},\\[7pt]
-R_{\mathrm{to}}, & r(q)>t_{\mathrm{to}}.
\end{cases}
$$

This reward does not monotonically prefer slower queries. It places the positive optimum inside the target interval and increasingly penalizes candidates on either side, including timeout-prone queries that are unsuitable as expansion anchors.

### 7.2 Seed-extensibility penalty

Let $R_S(q)$ be returned-row selectivity and $P_K(q)\in\{0,1\}$ indicate whether the execution plan uses an index access path. The complete score is

$$
S_{\mathrm{SQL}}(q)=S_{\mathrm{time}}(q)
-\gamma_{\mathrm{ext}}
\mathbb{I}\!\left[P_K(q)=0\ \wedge\ R_S(q)\ge\tau_S\right].
$$

The term discourages an index-free scan that returns a large portion of its input from becoming the only seed pattern merely because its runtime lies in the interval. It is a soft training penalty, not a diagnosis label or a post-hoc declaration of optimizability.

### 7.3 Measurement and exceptional outcomes

Each completed candidate is parsed once more, executed in a read-only session, and measured by the target DBMS. A successful in-window candidate becomes a seed only if its normalized AST has not already been accepted in the same local space. A timeout receives $-R_{\mathrm{to}}$; a residual parse, binding, or execution error receives $-R_{\mathrm{invalid}}$. Such outcomes remain part of the training signal but are never emitted as seeds.

## 8. Part-SQL scoring

### 8.1 Motivation and role

Execution feedback is available only after a complete query is produced. If each prefix receives zero reward, an agent must traverse a long sequence before observing whether its early table, join, and predicate decisions were useful. Part-SQL scoring supplies a dense empirical signal from previously executed queries.

This score is distinct from the Critic. The Critic is a learned parametric estimate updated through TD error. Part-SQL scoring is a non-parametric table of historical DBMS evidence indexed by grammar position. It can therefore score a prefix before the prefix is executable and before the Critic has learned an accurate value.

### 8.2 Grammar-position-aware keys

Every completed query is parsed into a unified SELECT parse tree. Internal nodes denote grammar constructs and leaves denote concrete actions such as a table, column, operator, function, or literal. A leaf is identified by

$$
k(t_i)=\left(L_k,\operatorname{grammarPath}(t_i),
\operatorname{tokenID}(t_i)\right).
$$

Thus, the same lexical token at different grammar positions is represented by different nodes. For example, MAX in a projection and MAX in a HAVING predicate are not pooled. Including the local-space identifier prevents unrelated table/join scopes from sharing evidence. <!-- AUTHOR VERIFY: local-space ID in actual key -->

### 8.3 Online score update

For node $v$, SAGE stores observation count $n_v$ and running mean $\mu_v$. After executing $q$, each visited leaf receives $S_{\mathrm{SQL}}(q)$:

$$
n_v\leftarrow n_v+1,
\qquad
\mu_v\leftarrow\mu_v+
\frac{S_{\mathrm{SQL}}(q)-\mu_v}{n_v}.
$$

Internal-node means are recomputed bottom-up from their observed children. Unseen nodes have neutral score zero until execution evidence becomes available. <!-- AUTHOR VERIFY: cold start -->

For prefix $q_p$, let $\operatorname{tokens}(q_p)$ contain its grammar-position-aware tokens:

$$
S_{\mathrm{part}}(q_p)=
\frac{1}{|\operatorname{tokens}(q_p)|}
\sum_{t\in\operatorname{tokens}(q_p)}\mu_{k(t)}.
$$

At a nonterminal step, the RL reward is

$$
r_i=\lambda_{\mathrm{part}}\,
\operatorname{clip}\!\left(
S_{\mathrm{part}}(q_{1:i}),-R_{\mathrm{to}},R_{\mathrm{hit}}
\right),
$$

with $\lambda_{\mathrm{part}}=0.1$. <!-- AUTHOR VERIFY: weight and clipping --> At terminal execution, $r_i=S_{\mathrm{SQL}}(q)$. This weighting keeps the terminal DBMS outcome dominant while providing direction at intermediate states.

### Algorithm 2: Online part-SQL scoring

~~~text
function ACCUMULATE_TREE(complete query q, score S_SQL(q), local space Lk):
    tree_path <- ParseSelect(q)
    for each grammar-position-aware leaf v on tree_path:
        count[v] <- count[v] + 1
        mean[v]  <- mean[v] + (S_SQL(q) - mean[v]) / count[v]
    recompute observed internal-node means bottom-up

function PART_SCORE(prefix qp, local space Lk):
    keys <- GrammarPositionKeys(qp, Lk)
    if keys is empty: return 0
    return Average(mean[key] if observed else 0 for key in keys)
~~~

### 8.4 SELECT-only worked example

Assume three previously executed queries have complete scores shown in comments:

~~~sql
SELECT o_orderkey FROM orders
WHERE o_custkey < 500;                         -- S_SQL = 0.80

SELECT o_custkey FROM orders
ORDER BY o_orderkey DESC;                      -- S_SQL = -0.20

SELECT o_orderkey, o_totalprice FROM orders
WHERE o_custkey < 1500;                        -- S_SQL = 0.60
~~~

For the prefix

~~~sql
SELECT o_orderkey FROM orders WHERE o_custkey <
~~~

the projection-position node for o_orderkey has mean $(0.80+0.60)/2=0.70$, while the predicate-position nodes for o_custkey and < also have mean $0.70$. The orders node in FROM aggregates all three observations and has mean $0.40$. Grammar nodes on the prefix are aggregated in the same bottom-up manner. The prefix score is the mean of these position-aware values and is returned without executing the incomplete SQL.

This SELECT-only example will replace the state-changing example in the current manuscript.

### 8.5 What averaging does—and does not—assume

Part-SQL scoring is intentionally a low-variance reward-shaping heuristic; it is **not** claimed to be a causal decomposition of runtime or a Shapley-value attribution over SQL fragments. However, the concern that SAGE ignores fragment interactions does not describe the complete learning mechanism:

1. The node key includes grammar path and local query scope, so evidence is conditioned on structural context rather than pooled globally.
2. A complete query score already contains the DBMS outcome of all interactions in that query; the running means aggregate that joint evidence.
3. The LSTM Actor and Critic condition on the entire ordered prefix and therefore learn interaction-dependent action values.
4. Part-SQL feedback supplements rather than replaces the terminal complete-query reward.

The mean provides a stable, bounded intermediate signal when evidence is sparse. Explicitly modeling every high-order token combination would leave most contexts unseen and recreate the sparse-reward problem. Nevertheless, the component's net contribution must be established empirically; Section 12 gives the isolated ablation and protocol.

## 9. Interleaved multi-space scheduler

Each local space has an independent Actor–Critic task and counters:

- $n_k^{\mathrm{trial}}$: completed episodes;
- $n_k^{\mathrm{hit}}$: distinct runtime-qualified seeds;
- $n_k^{\mathrm{stall}}$: consecutive scheduling slices with no new seed; and
- $b_k$: remaining episode budget.

The scheduler uses bounded round-robin slices rather than allowing one task to train until convergence. During the balanced phase, each active space receives $B_{\mathrm{slice}}$ episodes per cycle. A space becomes inactive when it exhausts $B_{\mathrm{space}}$, reaches its provisional seed quota, or stalls for $R_{\mathrm{stall}}$ slices. After every space receives its balanced allocation, any unfilled global seed budget is redistributed among non-exhausted spaces, again in bounded slices. This stops a hard space from consuming the full budget and an easy space from dominating the seed set.

### Algorithm 3: Training and interleaved seed discovery

~~~text
Input : database D, local spaces L, target interval [tlo, thi],
        total seed target Nseed, per-space and total budgets
Output: distinct runtime-qualified seed set S

initialize an Actor and Critic for every local space
initialize an empty part-SQL tree and S <- empty set
warm-start every local space for Bwarm episodes

while |S| < Nseed and total budget remains:
    Active <- spaces with budget, below current quota, and stall < Rstall
    if Active is empty:
        relax the per-space quota for non-exhausted spaces
        Active <- all non-exhausted spaces
    if Active is empty: break

    for each Lk in deterministic round-robin order over Active:
        new_seed <- false
        repeat Bslice episodes or until Lk's budget is zero:
            s <- empty SELECT state
            trajectory <- empty

            while s is nonterminal:
                mask <- GrammarSemanticMask(s, Lk)
                a <- sample MaskedActorPolicy(s, mask)
                s_next <- AppendAndParse(s, a)

                if s_next is a valid nonterminal prefix:
                    r <- lambda_part * Clip(PART_SCORE(s_next, Lk))
                else if s_next completes a SELECT query q:
                    execute q on D under the statement timeout
                    r <- CompleteQueryScore(q)
                    ACCUMULATE_TREE(q, r, Lk)
                    if RuntimeQualified(q) and q is a new normalized AST:
                        add q to S
                        n_hit[k] <- n_hit[k] + 1
                        new_seed <- true
                else:
                    r <- -R_invalid

                append (s, a, r, s_next, terminal) to trajectory
                s <- s_next

            compute one-step TD advantages for trajectory
            update Actor using policy loss and entropy regularization
            update Critic using squared TD loss
            n_trial[k] <- n_trial[k] + 1

        if new_seed: n_stall[k] <- 0
        else:         n_stall[k] <- n_stall[k] + 1

return S
~~~

## 10. Reproducibility configuration

The target interval is the same 2–10 s interval used by all methods in the paper. Values tagged AUTHOR VERIFY in the source will be checked against the released configuration before the PDF is posted.

| Component | Setting used |
|---|---:|
| Query scope | read-only SELECT |
| Local-space families | single table, two-table join, three-table chain join |
| Maximum join width | 3 tables |
| State encoding | one-hot over the local vocabulary |
| Actor | 1-layer LSTM, hidden size 128 <!-- AUTHOR VERIFY --> |
| Critic | separate 1-layer LSTM, hidden size 128 <!-- AUTHOR VERIFY --> |
| Actor optimizer | Adam, learning rate $1\times10^{-3}$ <!-- AUTHOR VERIFY --> |
| Critic optimizer | Adam, learning rate $2\times10^{-3}$ <!-- AUTHOR VERIFY --> |
| Discount $\gamma_{\mathrm{RL}}$ | 0.99 <!-- AUTHOR VERIFY --> |
| Entropy coefficient $\lambda_H$ | 0.01 <!-- AUTHOR VERIFY --> |
| Gradient clipping | global norm 5.0 <!-- AUTHOR VERIFY --> |
| Update batch | 32 transitions <!-- AUTHOR VERIFY --> |
| Training exploration | masked categorical sampling <!-- AUTHOR VERIFY --> |
| Inference | greedy masked decoding with duplicate fallback <!-- AUTHOR VERIFY --> |
| Maximum sequence length | 64 actions <!-- AUTHOR VERIFY --> |
| Target interval | [2 s, 10 s] |
| Statement timeout $t_{\mathrm{to}}$ | 20 s <!-- AUTHOR VERIFY --> |
| $R_{\mathrm{hit}}$ | 1.0 <!-- AUTHOR VERIFY --> |
| $\alpha,\beta$ | 1.0, 1.0 <!-- AUTHOR VERIFY --> |
| $R_{\mathrm{to}}$ | 2.0 <!-- AUTHOR VERIFY --> |
| $R_{\mathrm{invalid}}$ | 1.0 <!-- AUTHOR VERIFY --> |
| Extensibility penalty $\gamma_{\mathrm{ext}}$ | 0.2 <!-- AUTHOR VERIFY --> |
| Selectivity threshold $\tau_S$ | 0.8 <!-- AUTHOR VERIFY --> |
| Part-SQL weight $\lambda_{\mathrm{part}}$ | 0.1 <!-- AUTHOR VERIFY --> |
| Part-SQL cold-start score | 0 <!-- AUTHOR VERIFY --> |
| Warm start $B_{\mathrm{warm}}$ | 100 episodes per space <!-- AUTHOR VERIFY --> |
| Scheduling slice $B_{\mathrm{slice}}$ | 50 episodes <!-- AUTHOR VERIFY --> |
| Per-space budget $B_{\mathrm{space}}$ | 2,000 episodes <!-- AUTHOR VERIFY --> |
| Global budget | 20,000 episodes <!-- AUTHOR VERIFY --> |
| Stall threshold $R_{\mathrm{stall}}$ | 10 slices <!-- AUTHOR VERIFY --> |
| Training random seeds | 11, 22, 33, 44, 55 <!-- AUTHOR VERIFY --> |


