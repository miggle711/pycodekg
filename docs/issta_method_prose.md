# ISSTA 2027: Introduction to Discussion (prose draft, close to the submitted paper)

Sections I to VI, written to follow the submitted paper's text, headings and run-in labels. Wording is kept wherever the new study does not change what is described; edits are made only where the point-form draft says the new study differs. `[RESULT]` marks a number still to come from the runs, and `[CHECK]` marks something to confirm against the frozen code. Citation numbers are those of the submitted paper; new models and sources have `[CHECK]` markers. Section VII is not rewritten here.

---

## I. INTRODUCTION

Large language models (LLMs) solve many self-contained programming tasks [1] and are increasingly used to generate unit tests [2], yet their generated tests fall short in real repositories: in TestGenEval, a benchmark that scores LLM-generated test files for real GitHub patches across eleven Python repositories, even the best model, GPT-4o, reaches only 35.2% coverage and an 18.8% mutation score [3]. TestGenEval measures test quality using executability, coverage, and mutation score; the latter is the share of deliberately injected faults a test detects. We use TestGenEval because it evaluates generated test files for real repository patches across multiple Python repositories, aligning with our focus on patch-aware test generation in repository-level settings [3]. The study found that tests requiring models to mock or construct complex project objects are a recurring difficulty [3].

Such objects are often defined in other files, so a model needs repository context. Cross-file context substantially improves repository code completion [4], [5] and raises GPT-4's rate of compiling class-level tests from 34.8% to 61.9% [6]. Yet a whole repository exceeds context and cost limits, and more context is not automatically better: retrieval helps only when the retrieved context is relevant [7], a longer context window only slightly improves test coverage [3], and smaller models can be distracted by surplus context [6]. The question is therefore not how much context to give a model, but which.

Choosing context matters especially for code changes: industrial practice reports coverage per change at code review [8], and test generation has long targeted changed code [9], [10]. Yet LLMs struggle to target a change: on 353 Java pull requests, GPT-4o, prompted once with the diff, the source file and its existing tests, produced a test that failed on the pre-patch code and passed on the post-patch code, correctly validating the fix, for only 13% of the pull requests [11]. Of its outputs, 63% ended in errors, mostly from hallucinated or missing imports and types [11]. The same cross-file dependency appears in Python: a TestGenEval instance patches Django's `Right.get_substr` to build a `Substr` expression from `Value(-1)`; `Value` is defined in another file and the focal file (the source file under test) shows only its import, so a model given that file alone may have to infer how `Value` is constructed. The graph context lists `Value` and an outline of it.

We therefore investigate patch-aware knowledge graph (KG) retrieval: the entities a patch changes seed a bounded traversal (Section III-C) of a repository-level KG built by static analysis at the base commit. The traversal retrieves callers, callees and related classes across the repository, which are given to the model alongside the changed code's own source instead of the whole focal file. Classes are shown as outlines, test code is excluded, the raw diff is not shown to the model, and no issue description or agent workflow is needed.

We evaluate the approach on all 1,210 instances of TestGenEval's full setting, comparing these prompts (kg_only) with the benchmark's focal-file prompt (instruct). Both arms share one task text and name the same target function, so only the code context differs; this is a comparison of two prompt arms, not a test of context selection alone. Five open-weight models, from 4B to 117B parameters, run on every instance, and four more run on a stratified sample of 200 instances. The study is specified prospectively: every analysis was fixed in a written protocol before any confirmatory result, and 151 instances were set aside for development. The primary outcome is usable target-function mutation score, where a test file that fails scores 0, and each model is analysed separately with Holm's adjustment. The study addresses four research questions (RQs):

- RQ1 (KG Construction Quality): How accurately does the repository-level KG represent the structural relationships used for context retrieval?
- RQ2 (Patch-Based Subgraph Retrieval): How often do the entities a patch changes resolve to graph nodes, so that the patch anchors retrieval of repository-level structural context from the KG?
- RQ3 (Test Generation Quality): How do usable target-function mutation score, then executability and coverage, of LLM-generated tests differ between the patch-anchored KG arm and the focal-file baseline, for each model?
- RQ4 (Efficiency): How does patch-aware KG retrieval affect the cost of test generation, in preprocessing time and input tokens per request, relative to the retrieval-free baseline?

This paper makes three main contributions:

- We propose a patch-aware knowledge graph that captures the repository context relevant to a code change for unit-test generation.
- We present a retrieval-augmented testing approach that serialises a bounded graph neighbourhood around the patch-modified entities into the prompt, implemented in pycodekg, and a prospectively specified evaluation of it: shared task text, a leak check of every prompt, failing tests scored 0, a held-out development set, and per-model analysis with missing-data bounds.
- We report results for five main and four breadth models against TestGenEval's focal-file baseline, with each model's quality and token trade-off. [RESULT: one sentence on the headline.] A replication package (graphs, prompts, scripts, logs and analysis code) is released at fixed commits. [CHECK: where it is archived.]

## II. RELATED WORKS AND GAPS

### A. LLM-Based Test Generation

Search-based tools such as EvoSuite [12] and Pynguin [13] evolve test suites towards coverage goals. LLMs have helped such search escape coverage plateaus [14] and have generated tests from function signatures and documentation [15] or natural-language descriptions [16]. TestGenEval benchmarks complete test files for real repositories, scored by execution, coverage and mutation score [3]. Generated tests remain limited: at repository level, models reach low coverage and make frequent assertion errors [3]. On XRepoTest [17], LLMs perform well below their standalone level on repository-level tests. Adding the focal file as context helps most consistently, whereas retrieval helps only for some languages and settings.

Recent work adds explicit repository structure, mostly anchored to a focal method (Table I). TestAgent's agents query a test-specialised repository knowledge graph and execution tools, so their retrieval calls decide which context is gathered [18]. Static-analysis methods instead add focal-file types and dependencies [19], the whole module [20], or called-method bodies, call chains and related classes [21], [22] around the focal method. By contrast, our retrieval is anchored to the entities a patch changes and draws a bounded, multi-relation neighbourhood from a repository-wide graph rather than one file or class.

### B. Repository-Level Retrieval and Localisation

Retrieval-augmented generation conditions a model on documents retrieved from an external corpus [23]. For code, retrieval commonly ranks fragments by lexical or embedding similarity, as in RepoCoder's iterative retrieval for repository-level completion [5]. CodeRAG-Bench finds that good retrieved context helps, but existing retrievers often miss useful information where lexical overlap is limited, and more context does not automatically improve generation [7]. Graph-based approaches instead model relationships among repository entities. GraphCoder retrieves from a code-context graph around a completion target [24], and CodexGraph and RepoGraph let LLM agents query and navigate repository graphs [25], [26]. None of these targets unit-test generation. Graphs also support localising the code relevant to a reported issue. LocAgent navigates a heterogeneous graph of files, classes, functions and dependencies [27], and CoSIL iteratively searches module- and function-level call graphs [28]. We run no similarity-based retriever, so we compare KG context with the whole file and do not show that graph structure beats lexical or embedding retrieval.

### C. Change-Aware and Knowledge-Graph-Guided Test Generation

Prasad et al. maintain telecom test scripts with a continuously updated knowledge graph, change detection, retrieval and an agent [29]. ChaCo targets the lines a pull request leaves uncovered, prompting with the diff, the pull-request discussion and existing tests that call the changed functions, whose inclusion doubled the coverage added in its ablation [30]; DiffTestGen seeks tests that expose behavioural differences between versions [31]. Our approach instead generates a whole test file from scratch in one turn, without the diff, existing tests or execution feedback, so these suite-augmentation, version-difference and prototype methods are not comparable baselines.

### D. Research Gap

In Table I, structural context is anchored to a focal method or module, and change-aware methods show the model a diff or another change signal; the closest structural analogue, Prasad et al. [29], is a prototype without quantitative evaluation. Unlike LocAgent and CoSIL, which must infer the relevant entities from an issue description, we anchor retrieval to the patch itself, which every code change already produces and which pinpoints the changed code, so no issue report, iterative search or diff in the prompt is needed. Comparisons of context also often report pass rates and coverage over passing tests only, where an arm that fails more can still look stronger. [CHECK: cite two or three papers from A, or cut.] This leaves a narrower question: for the same target function and task text, without execution feedback, how does a bounded, multi-relation graph neighbourhood of the patch's entities compare with the whole focal file, in mutation score with failing tests scored 0?

---

## III. METHODOLOGY

The approach has five stages (Fig. 1): knowledge graph construction (Section III-A), seed identification from the patch (Section III-B), bounded breadth-first extraction (Section III-C), subgraph validation (Section III-D) and prompt serialisation (Section III-E); only the final generation request calls a model. Every graph and prompt in this study was built once, by one frozen version of the tool, before any confirmatory run.

### A. Knowledge Graph Construction

**Definition.** For a repository at a fixed commit, the knowledge graph is a directed, typed, attributed multigraph G = (V, E). Nodes V are files, classes, functions, methods, test functions and import statements; each edge e = (u, v, r, c) has a relation type r in R and a confidence label c in C = {exact, qualified, ambiguous}.

**Two-pass construction.** A per-file map pi: f -> (V_f, E'_f) parses each source file into the nodes it defines and edges whose targets are still bare names, in parallel across files. A resolution function rho: (union of E'_f, Index) -> E then runs once, sequentially, resolving every edge against Index, a repository-wide map from qualified name to node, so that G = (union of V_f, rho(union of E'_f, Index)).

**Schema.** Each node carries the metadata later shown to the model, such as a function's signature, docstring and source or a class's bases and attributes. Nested definitions also become nodes, since a patch can change them directly. Edge relations are `contains`, `imports`, `calls`, `accesses` (property reads), `inherits`, `uses` (class instantiation), `raises`, `decorated_by`, `overrides` (a method redefining an ancestor's), `tests` (test function to function under test), `depends_on` (imports a function body references) and `module_depends_on` (file-level imports).

**Resolution and confidence.** Unresolved edges carry local hints: the enclosing class for `self.method()`, a type inferred from an earlier constructor call, or an import path. An edge resolved through a hint is qualified; a bare name with exactly one repository-wide candidate is exact. A bare call with several candidates resolves to the caller's own file when exactly one candidate is there, since Python resolves bare names through the caller's module; otherwise the call edge is dropped rather than linked to every same-named method, as are calls with no in-repository candidate, typically library calls. For `inherits`, `uses` and `raises`, resolution takes the opposite approach: rather than dropping ambiguous candidates, every same-named match is linked and labelled ambiguous, since any of them could be the real target. (`tests` edges need no such resolution; they are derived directly from any already-resolved `calls` edge a test function makes.)

Three corrections to the resolver were made before the graphs used here were built. First, a name imported from outside the repository resolves through its module, so a library name such as `Counter` or `datetime.date` is no longer linked to a same-named repository class or function. Second, base classes, instantiations and calls resolve through the module the file imports. Without this, 97% of Django's `inherits` edges pointed at a same-named class in another file, almost all of them the base `Model`, so the real parent was missing from the graph. Third, a class defined inside a method no longer inherits that method's `self`, so calls made inside it reach the right function. [CHECK: edge counts per relation before and after the corrections, on the rebuilt graphs.]

### B. Patch-Based Seed Identification

Given a patch, a parser extracts every changed function or class name from the unified diff. A diff's hunks show only line ranges and nearby context, not which class or function a changed line belongs to, so each extracted name is resolved against the file's pre-patch abstract syntax tree (AST) to recover its real position in the file's structure. Each name is looked up in the graph, using the enclosing class to disambiguate matches within a file and falling back to the class for class-body attribute changes. If no changed entity resolves, the code file itself becomes the seed, so extraction never aborts but the subgraph is then centred on the whole file rather than the change. This process maps a patch P to a seed set S(P) subset of V, written S when P is clear from context.

### C. Context Extraction via Breadth-First Search

From the seed nodes S = S(P), a breadth-first search (BFS) collects the surrounding structural context as a subgraph G_S = (V_S, E_S). V_S = {v in V : dist_R'(S, v) <= d} is every node within d hops of S (two by default, fixed before the runs), where dist_R' is the shortest-path length traversing edges in both directions, restricted to a filter R' of relations: `contains`, `calls`, `accesses`, `inherits`, `tests` and `uses`. `depends_on` and `module_depends_on` are excluded from R', since these import-dependency edges only say that two files or functions are connected through some import without naming what is actually imported. Expanding on them scatters the subgraph across unrelated code with little test-relevant signal. E_S = {(u, v, r, c) in E : u, v in V_S, r in R'} is every R'-relation edge between two nodes in V_S, the induced subgraph rather than only the edges BFS actually traversed to reach them. Section V-E compares depth 1 with depth 2 on a fixed subset, as a sensitivity analysis only.

### D. Subgraph Validation

Each extracted subgraph is checked separately, since extraction can introduce faults the whole graph lacks. An instance is blocked if any of the four conditions fail. Every node has at least one edge in G_S, every edge's endpoints are subgraph nodes, no edge appears twice, and no two seeds share a (name, owning class) key. Seeds from a newly created file are exempt from the connectivity and seed-name checks. Warnings record seeds with no linked existing test, unexpected seed types, and empty or single-node contexts.

### E. LLM Serialisation and Prompt Construction

The validated subgraph is serialised into a prompt with two sections: the changed code (seed section) and its surroundings (context section). The task wording is not part of the serialised subgraph: both arms receive the same instructions (Section IV-B).

**Seed section.** One entry per seed node, since a patch can change more than one function or class, gives its name, type, module, owning class (for a method), signature, docstring, declared exceptions, full source and its own `imports` edges, naming the specific entities it imports; the module and owning class let the model write a genuine import and instantiate the class instead of fabricating either. The seed's source is taken from the post-patch focal file.

**Context section.** Subgraph edges are classified by relation and direction relative to the seeds: calls into a seed become callers, calls out become callees, and inheritance and instantiation edges from the seed or its owning class become related classes. A sibling methods list adds the other methods on the seed's class, such as a constructor whose side effects the seed depends on. Each entry gives the available metadata (name, type, module, owning class, signature and docstring) and its source where the graph stores it. A class node stores no source, so a class is rendered as an outline: its attributes, its constructor in full and its other methods as signatures, in at most 200 lines. Without the outline, a class that was only named appeared as an empty code block. A constants list adds the module constants that the target function uses, taken from its post-patch file; these occur in 108 of the 1,210 instances (8.9%), and values longer than 200 characters are cut (18 values in 16 instances).

Only entries attached directly to a seed or its owning class are rendered: callers and callees are one hop from the seed; related classes and sibling methods, reached through the owning class, are two. Callers, callees and sibling methods are each capped at the first m = 10 entries in breadth-first discovery order, since uncapped lists from high-fan-in seeds produced prompts up to several megabytes for a single instance; capping at 10 reduced the worst-affected instances by over half while keeping retrieval order deterministic (pycodekg commit 4482ac3).

Two filters apply to every prompt. First, related classes are rendered from exact edges only, since a class name matching classes in several modules was otherwise listed once per candidate. Second, because full-setting generation is from scratch, no test code reaches the prompt: test functions, test modules (including `testing/` directories and `conftest.py`) and test files are excluded, and callers that sit in test files are dropped. One serialiser version, with both filters, built all prompts, and a leak check over all 1,210 of them found no test code (Section IV-A). The seed and the constants come from the post-patch file; everything else comes from the graph at the base commit.

---

## IV. EXPERIMENT DESIGN

This is a prospectively specified study: every analysis was fixed in a written protocol before its results were seen, and later changes are logged with their date and reason. It is not an untouched holdout. Preliminary experiments were seen before the protocol was written: an earlier run over the whole benchmark and the analysis of its logs, a development pilot, and a comparison of output caps. Section VI-A says which of them informed which design choice.

### A. Dataset

All 1,210 instances come from the full setting of TestGenEval [3], in which a complete test file is generated from scratch for an accepted patch in one of eleven Python repositories (django, sympy, astropy, scikit-learn, matplotlib, xarray, sphinx, pytest, pylint, seaborn and flask); django and sympy account for most instances (Section VI-B). There are 1,117 graphs, one per repository and base commit, and all prompts were built once, at depth 2, by one frozen tool version, before any run. A leak check rebuilt all 1,210 prompts independently: they were identical to the stored ones, contained no test code and contained nothing from the reference test file.

**Development and confirmatory instances.** A stratified random draw of 151 instances, fixed before use, served as a development set for the pilot, the time limits and the cap comparison; it is exploratory only. The confirmatory analysis uses the other 1,059 instances, and any result over all 1,210 is labelled as including the development set.

**Eligibility.** An instance is eligible for a model if a kg_only context was built (true for every instance), its target function resolves from the patch and the post-patch source, its target has at least one mutant (decided once per instance, before any generated test runs), and neither arm's prompt plus the output cap exceeds the model's context window. An instance that exceeds it is excluded for that model in both arms; no prompt is truncated. Exclusions are counted per model and per reason. [RESULT: counts per rule and model.]

### B. Experimental Arms

Test generation runs under two arms. The knowledge-graph arm, kg_only, receives the prompt of Section III-E and no other repository code. The baseline arm, instruct, receives the whole post-patch code file the patch touches, with no structural retrieval, and names the same target function and owning class identified during seed resolution, so both arms test the same function.

The arms differ only in code context. They share one system message, one task text and one output format. The system message reads: "You are an expert Python software testing assistant. Your job is to generate a complete unit test file for code that was recently changed, using the context provided." The task text asks for a unit test file that tests the named target, aiming for high coverage including error cases and boundary conditions, importing and calling the code under test directly, followed by the same rules and output format in both arms. [CHECK: source is `inference/configs/shared_task.py` at testgeneval commit 66c37a8.] Sharing one text removes wording as a confound, so no separate matched-instructions ablation is needed.

TestGenEval's full-setting prompt lists the import statements that the reference test file uses for the code file as examples [3]. Neither arm does here, so that neither sees anything from the reference file, and our instruct scores are therefore not directly comparable with TestGenEval's published ones. Neither arm receives the raw diff, since the task is to test the code after the change.

### C. Models, Environment and Implementation

Nine open-weight models span four families (Llama, Qwen, Gemma and gpt-oss), dense and mixture-of-experts (MoE) architectures, general and code-specialised models, from 4B to 117B total parameters (Table II). Five main models run on every instance. Four breadth models run on a 200-instance sample, since all nine on the full benchmark did not fit the compute time. The main models were admitted in a fixed order, each after an end-to-end check and a cost rule; the first three had a timing run on the development set, while gpt-oss-120B and Qwen3-4B were admitted without one and queued after them. The breadth models run last, each after its own check. A model, once admitted, is not dropped for its results.

**TABLE II. Models evaluated (total / active parameters; a single value is dense) and serving settings.**

| HuggingFace repository | Parameters | Role | Context | Output cap | GPU | Precision |
|---|---|---|---|---|---|---|
| meta-llama/Llama-4-Scout-17B-16E-Instruct [34] | 109B / 17B | Main | 65,536 | 8,000 | 4 x A100 80 GB | 16-bit |
| Qwen/Qwen3-Coder-30B-A3B-Instruct [32] | 30.5B / 3.3B | Main | 98,304 | 8,000 | 2 x L40S | 16-bit |
| Gemma 4 12B (it) [CHECK: repository id, reference] | 12B | Main | 65,536 | 8,000 | 1 x L40S | bfloat16, thinking off |
| openai/gpt-oss-120b [36] | 117B / 5.1B | Main | 98,304 | 48,000 | 1 x H100 | MXFP4 (native) |
| Qwen/Qwen3-4B-Instruct-2507 [32] | 4.0B | Main | 32,768 | 8,000 | 1 x L40S | 16-bit |
| Qwen3.8-27B [CHECK: model name, repository id, reference] | 27.8B | Breadth | 98,304 | 8,000 | 2 x L40S | bfloat16, thinking off |
| openai/gpt-oss-20b [36] | 21B / 3.6B | Breadth | 98,304 | 48,000 | 1 x L40S | MXFP4 (native) |
| meta-llama/Meta-Llama-3.1-8B-Instruct [35] | 8.0B | Breadth | 65,536 | 8,000 | 1 x L40S | 16-bit |
| Qwen/Qwen2.5-Coder-7B-Instruct [33] | 7.6B | Breadth | 32,768 | 8,000 | 1 x L40S | 16-bit |

The breadth settings are as planned, each confirmed by its end-to-end check. [CHECK: after the checks.] The two gpt-oss models share a tokenizer and context limit.

Graph construction, patch parsing and subgraph extraction run on CPU and are deterministic for a given commit. Inference used the GPUs in Table II; evaluation used Intel Xeon Gold 6338, Intel Xeon Gold 5220R and AMD EPYC (Milan) CPU nodes (384 GB memory requested), in Apptainer [37] containers built from TestGenEval's testbed .sif files. Both arms get the same limits: 3,600 seconds per test command, 7,200 seconds for target-function mutation and 3,600 seconds for whole-file mutation. The container's own limit is the sum of these inner limits, so a slow instance is not cut off before its last sample. A mutation timeout restores the code file before the next sample runs. A compute-time budget was fixed before any result; an instance not evaluated within it is dropped from both arms. [RESULT: count of dropped instances. Cut this sentence if there are none.]

Both arms use identical generation settings for each model. Models were served with vLLM [38] 0.27.1 on an HPC cluster, at the precision in Table II, and queried through TestGenEval's client at temperature 0.8 and top_p 0.95 with a fixed seed; 0.8 replaced an initial 0.2, at which many completions looped until the token cap [39]. [RESULT: loop rate per model at 0.2, testgeneval#43.] The temperature was not tuned for either arm. Each instance is sent as one request for five samples, so pass@1 and pass@5 come from the same samples.

Each model has one output cap, the same in both arms and in every run, sent as `max_tokens` and recorded with each sample's finish reason. [CHECK: the submitted paper reports that vLLM 0.27.1 did not enforce the requested per-request max_tokens and used the `--override-generation-config` launch option as a workaround [40], [41]; the point-form draft says the server enforced the cap exactly (checked 1 December). Say which holds for the main run.] In the cap comparison, the 8,000-token cap visibly cut samples; in the main run no output exceeded five times its cap. [RESULT: samples stopped at the cap, per model and arm.] gpt-oss returns its reasoning apart from the answer, and only the answer is used. An empty completion scores 0. [RESULT: count per model and arm.] The cap for Qwen3-4B comes from a development comparison of 8,000 and 16,000 tokens on the pilot's older prompts, which is exploratory evidence transferred to the final prompts.

### D. Evaluation Metrics

Each generated test file is evaluated against the patched repository. Following TestGenEval, each test is first run alone, failing tests are dropped, and the remaining tests are run together; pass rates, coverage and mutation score are measured on this filtered suite. A claim made from our results therefore covers generation plus filtering: one surviving test out of twenty still counts. We report the share of tests kept and the unfiltered pass rate. Pass@k is the share of instances for which at least one of k samples has a test that passes after filtering, TestGenEval's pass@k definition.

Coverage and mutation score are recorded per sample over the whole focal file and over the target function(s), the line ranges of the function definitions the patch modifies, resolved from the post-patch source by AST analysis. The primary outcome is usable target-function mutation. Function-scoped metrics are primary, since RQ3 concerns the changed code and both arms target the same function; whole-file metrics are secondary, because the baseline sees the entire focal file and can gain incidental coverage of unrelated code, which would favour it for reasons unrelated to test quality. Target-function mutation runs on its own, with the same mutants in both arms; it is not filtered from a whole-file run. Whole-file coverage and mutation are measured on a 200-instance sample stratified by repository, drawn with a fixed seed before any result: django 74, sympy 39, scikit-learn 32, matplotlib 12, sphinx 12, pytest 11, astropy 7, xarray 7, pylint 3, seaborn 2 and flask 1.

A sample's score is defined by its outcome (Table III). Each instance's score is the mean over its five samples, zeros included, and the dataset average is the mean over instances, so each instance counts equally. An instance with an unknown sample is evaluated again, at most twice; mutation-budget timeouts are not re-evaluated, a decision fixed before any confirmatory job on cost grounds. An instance that still holds an unknown is dropped for that model in both arms and counted, and a sensitivity analysis scores the remaining unknowns as 0. A suite that never runs the target's file kills no mutants and scores 0, a rule set during evaluation and before any confirmatory analysis; a second sensitivity analysis treats these samples as unknown. [RESULT: unknowns per model, arm and repository, mostly Sphinx.]

**TABLE III. Score of a sample by outcome.**

| Sample outcome | Score |
|---|---|
| The filtered suite passes together and every target mutant finished | Its target-function mutation score |
| No test passes alone, the file fails to import or run, or the filtered suite fails together | 0 |
| The filtered suite passes but never runs the target's file | 0 (sensitivity: unknown) |
| The test command exceeded its time limit, with no infrastructure failure | 0 (sensitivity: unknown) |
| Mutation stopped early, the container was killed, or the log is missing or short | Unknown |
| The sample's mutant count differs from the instance's | Unknown |

Other outcomes are executability (pass@1 as the mean over the five samples, filtered pass@5 and the unfiltered pass rate), target-function mutation and coverage among instances that both arms pass, usable target-function coverage (defined like the primary outcome), the completion rate (the share of samples whose target, and whole-file, mutation finished), and cost (RQ4). Whole-file scores favour the arm that sees the whole file. We do not report any_pass_at_k.

### E. RQ1 KG Construction Quality

Accuracy is measured as precision, the share of sampled edges whose claimed relationship holds in the source code, over all edges and over the edges that can reach kg_only prompts; a small case study of missed calls illustrates recall. This is redone on the rebuilt graphs of Section III-A.

**Sampling frame.** One graph per repository, built at its most recently built commit, weights repositories by size rather than by how many of their commits the benchmark includes. Of the eleven graphs' [RESULT] edges, [RESULT] can reach a kg_only prompt under the serialiser of Section III-E; we report accuracy over both the full graph and this rendered subset. [CHECK: the submitted paper included test-code edges in the sample because a pilot draw on django found 27 of 28 test-source `inherits` edges wrong; the point-form draft's margin of error assumes 80 non-test edges. Say whether test edges are still sampled.]

**Sample size and stratification.** [RESULT: sample size.] The edges are stratified by how they were produced (Table IV): syntactic (`contains`, `imports`, `depends_on`, `module_depends_on`, `decorated_by`, read from the syntax tree); resolved_confident (`calls`, `inherits`, `uses`, `accesses`, `overrides`, `raises` resolved to a single candidate or through a hint); and resolved_ambiguous (the same relations with all same-named candidates linked).

**Labelling and reporting.** Labellers label each edge correct, incorrect, or unsure against written per-relation criteria, marking an edge incorrect if the relation fails or an endpoint is the wrong definition. [CHECK: number of annotators and shared edges on the rebuilt graphs.] Disagreements are resolved by discussion, and we report agreement. [RESULT: labeller agreement.] Per-stratum accuracy carries a Wilson 95% interval. Overall accuracy and its 95% interval are

p_hat = sum over h of W_h p_hat_h,  p_hat +/- 1.96 sqrt( sum over h of W_h^2 p_tilde_h (1 - p_tilde_h) / (n_h + 4) ),  (1)

with both interval bounds clipped to [0, 1], where W_h is stratum h's share of non-test edges, p_hat_h its raw accuracy, and p_tilde_h = (x_h + 2) / (n_h + 4) the Agresti and Coull adjusted proportion for x_h correct of the n_h edges labelled correct or incorrect, used only in the variance so that a stratum at 0 or 100% still contributes. Accuracy over rendered edges applies (1) to the flagged edges, with W_h each stratum's share of rendered edges. For recall, one randomly selected non-test function with 3 to 15 call sites was selected from each repository (11 functions, 69 call sites). Each call targeting a definition within the same repository was checked for a corresponding correct `calls` edge. Because call sites are clustered within only 11 functions, the result is descriptive of the inspected functions rather than an estimate of repository-wide recall. [CHECK: repeat on the rebuilt graphs or keep the submitted case study.]

**TABLE IV. Strata (all edges, test and non-test combined).** [RESULT: all edges, share, edges rendered in main-run prompts and sample, per stratum, on the rebuilt graphs.]

### F. RQ2 Patch-Based Subgraph Retrieval Evaluation

Localisation is assessed per instance: each patch-affected function, method or class is resolved against the KG, and the instance is labelled complete (all resolved), partial (some) or failed (none); instances whose patch creates the focal file are reported separately. Retrieved subgraphs are described by node and edge counts (median and mean, as sizes are right-skewed), the share of non-seed nodes outside the focal file, and the number of instances without non-seed context. These describe what retrieval recovers, of which the prompt shows only the parts within two hops of a seed (Section III-E); usefulness is assessed in RQ3.

### G. RQ3 Statistical Analysis

RQ3 pairs each model's kg_only and instruct results on the same instance and reports each model separately, with d the kg_only score minus the instruct score. The analysis plan and code were frozen before any confirmatory result. The primary analysis uses the 1,059 confirmatory instances that are eligible for the model (Section IV-A); results over all 1,210 are labelled as including the development set. The primary outcome is compared as the mean of d with a 95% bootstrap interval that resamples whole instances (10,000 resamples). Mutation score and coverage are paired but bounded, skewed and often tied, so normality cannot be assumed; they are also compared with the nonparametric Wilcoxon signed-rank test [43], with the matched-pairs rank-biserial correlation r as the effect size. The test is reported apart from the estimate, not as evidence of a particular mean gain. Because filtered pass@5 is a paired binary outcome, it is compared with the exact McNemar test [42], a nonparametric test that uses only the instances exactly one arm passes, with a paired bootstrap 95% interval (10,000 resamples) for the difference, on the instances resolved in both arms; pass@1 is descriptive. Coverage and mutation score among passing samples are compared on instances both arms pass. P-values are Holm-adjusted within four families (main or breadth models, crossed with primary outcome or pass@5), on confirmatory instances only, and the headline rests on the main-model primary family. Breadth estimates are weighted by each repository's sampling rate and bootstrapped within repositories.

Robustness analyses are descriptive: missing-data bounds with tipping values, pass@5 bounds, attrition by repository and stage, per-repository and leave-one-repository-out estimates, and prompt length against d. RQ1 uses per-cell Wilson intervals and a cell-weighted estimate (Section IV-E); RQ2 and RQ4 are descriptive.

A positive, Holm-significant result is evidence for that model on its eligible instances; several positive models do not show that knowledge-graph context helps LLMs in general. Statements across models use only the instances eligible for every model compared. An interval that includes zero is not equivalence, and bounds that span zero mean the direction is not robust. For each model we report the quality and token trade-off, kg_only's saving in input tokens next to the estimate and its full interval, in a fixed sentence. No non-inferiority margin was set, because none could be justified in advance, so we make no non-inferiority or equivalence claim. No retrieval baseline is run, so no advantage is attributed to graph structure itself; a token-matched retrieval baseline is future work.

### H. RQ4 Instrumentation

Three costs are measured. KG construction time is wall-clock time for the parsing pass pi (file discovery and parallel AST parsing) and resolution pass rho (aggregation, indexing and edge resolution), from checkout at the base commit. This cost is paid once per commit, not per instance, since instances sharing a base commit reuse the same graph. Per-instance retrieval time covers seed identification, breadth-first expansion and the post-patch seed refresh (Sections III-B and III-C), excluding graph loading, validation and serialisation. Prompt size is the number of input tokens per request reported by the inference server, counted with each model's own tokenizer over the complete prompt; output tokens are recorded the same way, per sample, both from the confirmatory runs. Generation latency is not measured.

## V. RESULTS

### A. RQ1 KG Construction Quality

[RESULT: written once the labels exist on the rebuilt graphs.] The paragraph keeps the submitted structure: the stratified estimate of the share of correct edges in the eleven graphs with its 95% interval; accuracy by resolution confidence, with Wilson intervals per cell (non-test and test sources apart); why the overall estimate is lower than the accuracy of the edges that matter (the share of resolved_ambiguous edges and the share of them with test-code sources); accuracy among edges that could reach a kg_only prompt; unsure labels; agreement between the two annotators on the shared edges; and recall in the case study. An **Error pattern** paragraph then describes the incorrect edges by resolution confidence and relation, with examples. [CHECK: the three resolver corrections are expected to remove the same-named `Model` and `Meta` links described in the submitted paper, so this paragraph may change; report the before and after edge counts per relation.]

### B. RQ2 Patch-Based Subgraph Retrieval

Of the 1,210 instances, 5 create a new focal file and were excluded from localisation. Of the remaining 1,205, all changed entities resolved to seed nodes in 997 (82.7%), some in 172 (14.3%) and none in 36 (3.0%), so at least one resolved in 1,169 (97.0%).

For the 1,169 localised instances, depth-2 retrieval recovered a median of 233 nodes (mean 506.4; 90th percentile 1,305) and 347 edges (mean 819.2; 90th percentile 2,099); all 1,169 subgraphs contained at least one non-seed node. A median of 86.7% (mean 75.4%) of non-seed nodes lay outside the focal file. Of what reaches the prompt (Section III-E), 3,212 of 5,115 related-class entries (62.8%) across the 1,210 main-run kg_only prompts named a class from a module other than the seed's, in 655 prompts. These figures are recomputed on the rebuilt graphs and replace those of the submitted paper.

### C. RQ3 Test Generation Quality

A leak check of all 1,210 kg_only prompts found no test function, test module or test file in any prompt (Section III-E), so RQ3 uses the 1,059 confirmatory instances eligible for each model (Section IV-A) and not a leak-free subset. Table V gives each arm's outcomes and paired differences for each main model; n varies by model because an instance counts only if it fits the model's context in both arms and none of its samples remains unknown. [RESULT: Table V, one row per model, with the mean of d, its 95% bootstrap interval, the Holm-adjusted p-value and r.]

**Usable target-function mutation score (primary).** [RESULT: for each main model, the mean of d with its interval, in points, and whether the interval includes zero; state the headline for the main-model primary family only, naming the population (confirmatory, eligible instances).]

**Executability.** [RESULT: filtered pass@1 and pass@5 for each arm and model, and the difference. State the direction for each model. The submitted paper found kg_only lower for every model; do not carry that over unless it holds.]

**Target-function coverage and mutation score among passing files.** [RESULT: on instances both arms pass, the difference in target-function coverage and in mutation score, per model, with the number of instances. Coverage and mutation are measured on the filtered suite (Section IV-D). Say that these comparisons rest on fewer instances than the primary outcome.]

**Whole-file metrics (secondary).** [RESULT: whole-file coverage and mutation on the 200-instance stratified sample, per model and arm.]

**Missing data and robustness.** [RESULT: instances unknown per model, arm, repository and stage, most of them Sphinx; the missing-data bounds and tipping values; unknowns scored as 0; per-repository and leave-one-repository-out estimates, naming any repository that drives the result.]

**Stale seeds.** In 93 of the 1,210 instances (7.7%), kg_only kept pre-patch source for a target (Section III-E). In a post hoc sensitivity analysis that excludes them, every main-model estimate moved 0.31 to 0.50 points toward kg_only, and no direction or zero-crossing changed.

**Breadth models.** [RESULT: the four breadth models on the 200-instance sample, estimates weighted by repository sampling rate, reported as less precise.]

**Including development instances.** [RESULT: results over all 1,210 instances, labelled as including the 151 development instances.]

### D. RQ4 Efficiency

**Preprocessing cost.** The 1,117 repository-commit KGs built for the dataset took a median of 14.3 s each, almost all of it parsing (mean resolution 3.1 s). The mean was 246.4 s, driven by 53 sympy graphs that took 5 to 91 minutes each: generated integration-rule files define hundreds of functions inside one function, and the per-closure type pass is slow on them (179 s against 1.6 s without it). Every graph was completed. Construction is a one-time cost per commit, but the 1,210 instances required 1,117 distinct KGs (1.08 instances per graph), so on this benchmark it is effectively a per-instance cost, a mean of 227.4 s. Subgraph extraction took a mean of 0.39 s per instance (median 0.30 s; maximum 1.59 s). These costs are recomputed on the rebuilt graphs; the submitted paper's mean of 26 s per instance no longer applies, and the abstract must change with it.

**Prompt size.** [RESULT: Table VI, mean input tokens per request by model and arm, with kg_only's saving, from the confirmatory runs, counted with each model's own tokenizer. State whether the saving holds for every model. The submitted paper's remarks about instruct prompts lost to context limits and about test functions in kg_only prompts no longer apply, because a prompt that does not fit a model's context is excluded in both arms and no prompt holds test code.]

**Output tokens (secondary measure).** [RESULT: output tokens per sample by model and arm. Absolute counts are not comparable across models because the gpt-oss counts include reasoning tokens; gpt-oss returns its reasoning apart from the answer, and only the answer is scored.]

### E. BFS-Depth Sensitivity Analysis

A one-model sensitivity analysis on Qwen3-Coder-30B tests the main experiment's depth of two hops (Section III-C). It compares kg_only prompts at depth 1 and depth 2 on a fixed subset of instances, with the same task text, generation settings and scoring as the main runs. [CHECK: subset and its size.] Depth 1 differs from depth 2 only in class-level context (Section III-E). [RESULT: the number of instances whose depth-2 prompt differs, the mean increase in prompt length, and the paired difference in the primary outcome with its interval (Table VII).] Depth was fixed at two before the runs, so this analysis is a sensitivity analysis only and does not change the main design. The submitted paper's temperature cells (T = 0.6 and 1.0), its OpenRouter and FP8 description and its leak rows are dropped.

## VI. DISCUSSION

### A. Interpretation of Results

This subsection depends on the results and cannot be written before them. The submitted paper's argument was a trade-off: the baseline produced passing files more often, while the graph prompt's passing files exercised the target more thoroughly. Two of its explanations no longer hold under the new design and must not be carried over: the baseline no longer lists the reference test file's imports, and both arms now share one task text, so the graph prompt's request for error cases and boundary conditions cannot explain a difference. What remains available is the content difference itself: the baseline shows every import, constant and helper in the focal file, whereas the graph prompt shows only code attached to a seed or its owning class, with classes as outlines and module constants used by the target. [CHECK: write **Interpreting RQ3** and **Findings in the context of prior work** once Table V exists, and classify failure causes if a claim about missing imports is to be made, because the submitted paper did not.]

### B. Limitations and Threats to Validity

**Internal validity.** The study is not an untouched holdout. Preliminary experiments were seen before the design was fixed: an earlier whole-benchmark run, its log analysis, the pilot and the cap comparison. The 151 development instances are exploratory and kept out of the confirmatory analysis. Unfinished samples were re-evaluated at most twice (mutation-budget timeouts were not), and an instance that still holds an unknown is dropped for that model in both arms, so the estimate covers complete instances, possibly an easier subset. We therefore report attrition by model, arm, repository and stage, missing-data bounds and tipping values. [RESULT: unknowns per model and arm.] Generation was one request of five samples per instance with a fixed seed; the server does not guarantee identical output, and whole runs were not repeated, so the bootstrap reflects variation across instances only. Settings were transferred between stages: Qwen3-4B's output cap came from the development set with earlier prompts, and the other caps follow their own validation runs. In 93 of the 1,210 instances (7.7%), kg_only kept pre-patch source for a target; excluding them moved every main-model estimate 0.31 to 0.50 points toward kg_only and changed no direction or zero-crossing (Section V-C). Static analysis cannot represent dynamic dispatch, runtime registration or framework routing, so it misses some edges: registry or factory calls (5 of 51 sampled instances), some chained calls and ambiguous calls on untyped receivers. It also makes some wrong edges: unrelated same-named imports, library receivers linked to repository methods and false self-recursion. The audit found that these rarely reach a kg_only prompt. [CHECK: restate the counts for the rebuilt graphs.] Callers, callees and siblings are capped at ten and classes appear as outlines, so the context is thinner than its structure suggests; the caps apply to every instance and prompt sizes are reported (RQ4). Unlocalised instances, which fall back to the focal file, are reported in RQ2.

**Construct validity.** The primary outcome mixes running and testing well, so a model can score higher either way; executability and quality among instances both arms pass are therefore reported beside it. Suites are filtered, with failing tests dropped first, so one surviving test in twenty counts: the claim concerns generation together with filtering. Mutation score is a proxy: mutants are generated for the target only and are the same in both arms, equivalent mutants count as surviving, readability and intent are not measured, and a test that exposes a genuine defect scores as a failure [44], [45]. Both arms share these biases. Only the code context differs between arms, in content and in length, and no similarity-based baseline is run, so no advantage is attributed to graph structure itself; prompt length against d is descriptive. Our instruct scores are not comparable with TestGenEval's published ones, because the arm no longer lists the reference test file's imports. RQ1 measures the precision of prompt-reachable edges, not recall, and the prompt format was not compared with alternatives.

**External validity.** The dataset covers eleven repositories and is dominated by django (452 of 1,210 instances) and sympy (236); flask has 2 and seaborn 12. We report per-repository and leave-one-repository-out results and do not claim even generalisation. [RESULT: whether one repository drives the finding.] Results may not hold for proprietary models, other settings or other languages: the evaluated models are open-weight, from 4B to 117B parameters, under the settings in Table II, and breadth estimates are less precise. The task is one-turn whole-file generation without execution feedback, existing tests or a diff, and agentic or suite-augmentation settings may differ. The repositories are public and may appear in training data; this affects both arms and cannot be ruled out. The study uses the benchmark's accepted patch, whereas real patches may be incomplete or bundle unrelated changes.

**Conclusion validity.** Models are tested separately, with Holm's adjustment within the main and breadth families, and the headline rests on the main-model primary family; statements across models use only the instances eligible for all of them. Wilcoxon's test assumes symmetric differences, so it is reported apart from the mean and its interval, and instances within a repository may not be independent. No non-inferiority margin could be justified in advance, so we make no non-inferiority claim, and an interval that includes zero is not equivalence. RQ1 rests on 80 non-test edges, which gives about 11 points at 95% and wider per stratum; the size was chosen for labelling time. [RESULT: labeller agreement on the rebuilt graphs.] [CHECK: the submitted design sampled 110 edges.]

**Future directions.** These limitations suggest comparing against semantic retrieval baselines and a token-matched retrieval baseline, ablating context selection separately from presentation, adapting traversal depth, testing other languages, settings and change signals, and testing whether adding setup context such as imports and fixtures recovers executability. [CHECK: Section VII is not drafted here.]

---

## Changes from the submitted paper, for Sheryl

- **Section I:** reframed as one prospectively specified study on all 1,210 instances, a shared task text, five main and four breadth models, the new primary outcome, and rewritten RQ2 to RQ4 wording and contributions.
- **Section II:** A to C kept and tightened, with a sentence in B saying no similarity retriever is run; D rewritten, with a `[CHECK]` on the passing-only reporting claim and a literature search for Oct 2026 to Jan 2027.
- **Sections V and VI:** V-A and V-C are skeletons with `[RESULT]` markers, because the labels and scores do not exist yet. V-B and V-D carry the recomputed numbers from the draft. V-E becomes a depth-1 against depth-2 sensitivity analysis. VI-A is a note, not prose. VI-B is rewritten from the draft's threats list, in the submitted paper's run-in style.
- **Section III:** the resolver corrections (III-A), the post-patch seed (III-E), class outlines, module constants, the test-code exclusion and the 10-entry caps now apply to every prompt. The instructions section left III-E and became the shared task text of IV-B.
- **Section IV-A:** all 1,210 instances (the submitted paper used the 725 leak-free subset), a 151-instance development set held out, an eligibility rule per model.
- **Section IV-B:** one shared system message and task text, no import examples in either arm.
- **Section IV-C:** nine models (five main, four breadth) in place of seven, a fixed seed, one request of five samples in place of separate pass@1 and pass@5 runs, new evaluation limits and nodes.
- **Section IV-D:** filtered pass@k and usable target-function mutation, failing files scored 0 in place of "undefined", unknown outcomes handled by re-evaluation and sensitivity analyses.
- **Section IV-G:** each model analysed separately, a mean-difference estimate with a bootstrap interval, Holm within four families, robustness analyses.
- **Sections IV-E, IV-F and IV-H:** kept, with RQ1 redone on the rebuilt graphs and RQ4's token counts coming from the confirmatory runs.

## Open points

1. **vLLM token cap.** The submitted paper says the server did not enforce `max_tokens`; the point-form draft says it did. Flagged in IV-C.
2. **RQ1 sample.** The submitted design sampled 110 edges including test edges. The draft's margin of error assumes 80 non-test edges. Flagged in IV-E.
3. **New models.** Gemma 4 12B and Qwen3.8-27B need repository ids and references. "Qwen3.8-27B" is copied as written in the draft.
4. **Cross-references.** IV-A now points to Section VI-B for repository skew (the draft's own lettering called it VI-C), and III-C to Section V-E for the depth comparison.
5. **Table numbers.** The draft fixes Tables I to IV; I used V for RQ3 outcomes, VI for prompt size and VII for the depth analysis. Renumber if the layout differs.
6. **Abstract and Section VII.** The abstract's 26 s of preprocessing, the 96.3%, 96.9%, 42 to 48% and pass@1 claims, and the conclusion all depend on the new numbers and are not drafted here.
7. **Per-line cost.** The submitted RQ4 gave preprocessing per thousand lines of code; the draft has no such figure, so it is omitted.
