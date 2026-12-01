# Elementary Condensation

*Draft 1 — skeleton prose, no flourishes. Footnotes are placeholders.*

---

## 1. There's this paper

A while ago I got nerd-sniped by a paper called [*Condensation: a theory of concepts*](https://www.sameisenstat.net/doc/condensation-25-07.pdf) (Eisenstat 2025). It's the kind of paper where the abstract makes a claim so clean you assume you must be misreading it: roughly, *there is a right answer to "what are the concepts in this data," and any two agents who carve it up well enough will agree on what those concepts are*.[^1]

That's a big claim! It would mean "concept" isn't a vibes word. There'd be a fact of the matter about whether your sparse autoencoder found a concept or just a direction.

The paper itself is forty pages of lattice theory and conditional entropies. There's no algorithm — it tells you what a good carving *looks like*, not how to find one. I spent a [slightly embarrassing](https://universalprior.substack.com/p/elementary-infra-bayesianism) amount of time trying to get the basic objects to do something on a computer. This post is how far I got.[^2]

[^1]: Theorem 4.15, if you want to look it up. The actual statement is about *amalgamations* of latent variable models and is considerably more hedged than my gloss.

[^2]: Most of the code was written by Claude in a single long session, which I'll have things to say about in a different post. The mistakes in interpretation are mine.

## 2. Facts, scopes, and a score

Here's the version I eventually got to compile in my head.

You observe some variables — three tokens, say. A *representation* of that data, for our purposes, is a list of **facts**, each tagged with a **scope**: the set of observations the fact is about. "Topic = animals" with scope {1,2,3}. "Second word = cat" with scope {2}. A fact is a piece of information; its scope says which observations it's a piece of information *about*.[^3]

Most possible scopes are unused. With three tokens there are seven non-empty subsets, so seven possible scopes; a typical representation files something at three or four of them and leaves the rest empty. *Which* scopes get facts — that's the structure the theory cares about.

Now the score. You'll be asked a question: "tell me about subset A." You answer by reading every fact whose scope *overlaps* A. The score χ(A) is the bits you read. You want χ(A) small for *every* A — never read a fact that isn't about your question, never read the same fact twice.

The paper's main result, stated loosely: it doesn't tell you how to find good (fact, scope) pairs. It tells you that any two representations that score well *enough* must have filed essentially the same facts at essentially the same scopes.[^4] That's the precise sense in which concepts are "out there" — not that there's a Platonic answer waiting, but that good answers converge.

[^3]: The paper calls the facts Y_A (latent variables, indexed by their scope A) and the whole collection a "latent variable model." I'm going to keep saying "facts" and "scopes" because the moment I write Y_A my eyes glaze over, and I wrote this.

[^4]: Theorem 4.15. The agreement is "cumulative" — the information at-and-above any scope matches, even if two representations distribute it across the levels differently. There's an approximate version (5.8) for representations that score well but not perfectly, which is the one that matters in practice since perfect scores are rarely achievable.

## 3. The same three tokens, filed three ways

Let me make that concrete. Three tokens, one hidden topic: a fair coin picks *animals* or *tools*, then each token is independently one of two words from that topic. Four bits total: one topic bit (shared) and three which-word bits (private).

Here are three representations of the same data. For each, I'll say what facts go at what scopes, then score them.

**Trivial.** No shared facts. Each token, raw, at its own singleton scope. Three facts of two bits each.

*[figure: three folders {1}{2}{3}, each holding "tokenᵢ (2 bits)"]*

Ask about token 1: read 2 bits. Fine. Ask about tokens 1 and 2: read 4 bits — but H(X₁, X₂) is only 3, because they share a topic. You read the topic bit twice, once baked into each token. Every multi-token question overpays by the number of *extra* topic copies you read.

**Oracle.** Topic at scope {1,2,3}. Each which-word bit at its own singleton. Four facts, one bit each.

*[figure: {1,2,3} folder holds "topic"; {1}{2}{3} each hold "whichᵢ"]*

Ask about token 1: read topic (overlaps) + which₁ = 2 bits = H(X₁). Ask about tokens 1 and 2: topic + which₁ + which₂ = 3 bits = H(X₁, X₂). Every question costs exactly its entropy. This is perfect — χ(A) = H(X_A) everywhere.

**Misfiled.** Same four facts as the oracle, but topic at scope {2,3} instead of {1,2,3}. Now token 1's singleton scope has to hold the *full* token (topic + which₁) — otherwise you couldn't reconstruct it from the facts that overlap {1}.

*[figure: {2,3} holds "topic"; {1} holds "token₁ (2 bits)"; {2}{3} hold "whichᵢ"]*

Ask about token 2 alone: topic + which₂ = 2 bits. Fine. Ask about tokens 1 *and* 2: token₁ + topic + which₂ = 4 bits, but H is 3. The topic bit lives in two places — once explicitly at {2,3}, once smuggled inside token₁ at {1} — and any question spanning both reads it twice. The score is perfect everywhere *except* the three subsets that include token 1 and at least one other token; there it's exactly one bit over.

| ask about | H(X_A) | trivial | oracle | misfiled |
|---|:-:|:-:|:-:|:-:|
| {1} | 2 | 2 | **2** | 2 |
| {1,2} | 3 | 4 | **3** | 4 |
| {2,3} | 3 | 4 | **3** | 3 |
| {1,2,3} | 4 | 6 | **4** | 5 |

So the score does the obvious thing: it's lowest when the shared fact is filed at exactly its true scope, and it tells you *which questions* pay for a misfile. Nothing deep yet — we built these by hand. The question is whether a *learned* representation looks more like the oracle or more like the other two.

## 4. A model gives you facts; scope is your problem

Say you train a sparse autoencoder on the residual stream of a language model. Out comes a list of features. What you've got is a bag of *candidate facts* — directions in activation space that fire on some inputs and not others. The SAE doesn't hand you their scopes. It doesn't even ask the question.[^5]

This is, I think, the part where condensation makes contact with interpretability practice. The standard SAE workflow looks at *where* features fire (top-activating examples) and *what they do* (steering, attribution). It doesn't ask *which observations is this feature about* — which is exactly the scope question. Condensation forces you to ask it, and how you answer turns out to matter.

I tried it on the three-token topic data. Train a tiny language model; it learns a clean internal topic feature (a linear probe reads it off perfectly). So we have the right *fact*. What's its *scope*?

The natural first answer is **attribution**: erase the feature, see which predictions break. Predictions of tokens 2 and 3 break (the model was using topic to narrow them down). Token 1 doesn't (it's predicted from nothing, before topic is known). So attribution says: scope {2,3}.

That's the misfiled representation from the table above. The score lights up at exactly the three subsets it should. The model found the right fact; *attribution gave it the wrong scope*. And the reason is structural — topic doesn't exist in an autoregressive model until token 1 is read, so the model can't *use* it for token 1, so attribution can't *see* that it's about token 1.

The other answer is **mutual information**: scope = the positions the feature is correlated with. Topic is correlated with all three (each token's high bit *is* the topic). MI-scope says {1,2,3}. That's the oracle. Score goes to zero.

So scope-assignment is a real choice, the two obvious methods disagree, and the score tells them apart. I'm going to use MI-scope from here, because it's the one that recovers the generative structure on this toy — but I want to flag that "the one that makes the theory work" is not the same as "the right one," and I'll come back to this.[^6]

[^5]: People [noticed](https://www.lesswrong.com/posts/BstHXPgQyfeNnLjjp/condensation) the SAE connection in the comments on Demski's post — Adrià Garriga-alonso put it as "SAEs do this; but it's a fresh way of looking at it." As far as I know nobody's actually tried computing the score; that's what the rest of this post is.

[^6]: "What it affects" and "what it's about" are different *semantics*, not two estimators of one thing. Attribution is the right scope if your questions are about the model's *predictions*; MI is right if they're about the *data*. Condensation as written is about the data.

## 5. Does it track anything on real text?

Okay, but that was four bits of hand-built data. Does the score say anything about decompositions people actually use?

I trained a small language model on TinyStories, took 50,000 sentence openings of eight words each, and decomposed the residual stream three ways: a sparse autoencoder, PCA, and random projections. For every feature, I computed its mutual information with each of the eight word positions and labeled it with the positions it's most about — its drawer.

Here's where each method's features ended up:

*[figure: tag-size histogram — SAE has features at every drawer size 1..8; PCA and random only at sizes 1-2]*

SAE features land at every level of the cabinet. Three of them go in the {1..8} drawer — they're about the whole opening. Thirty-odd go in mid-sized drawers. PCA and random projections produce *only* size-1 and size-2 features — every one of them is about the last word and maybe the one before it.

What's in the SAE's {1..8} drawer? Its top feature, by total mutual information, fires on "once upon a time there was a." That's a *fact about the whole opening* — if you know it, you know something about all eight words. PCA's top feature fires on the last word being "to," "and," "was," or "in." That's a fact about one word.

I checked this wasn't just me squinting: gave the top features to Claude with twelve examples each, asked for a one-sentence explanation, then scored the explanation by whether Claude could predict the feature on held-out examples from the explanation alone. SAE's mean accuracy: 0.62 (top feature 0.95). PCA, random: ~0.53, chance.[^6]

The condensation score moves the same direction. With each method given a budget of four features, SAE roughly *ties* the trivial baseline (just store each word raw); PCA and random lose to it by 1.5-3 bits.[^7] SAE's curve slopes the right way — its global features cost a little when you ask about one word, pay off when you ask about many. PCA's slopes the wrong way.

[^6]: The auto-interp setup is the standard neuron-explainer one (Bills et al. 2023). Nothing fancy.

[^7]: "Ties trivial" is the honest framing. The data only has so much shared structure (eight words of a children's story); the trivial filing is already pretty good. The result is that SAE matches it with four explainable features while the others can't.

## 6. The part where I admit I don't know

So is the conditioned score an SAE eval metric? I think the honest answer is: *it's a metric for something, and that something correlates with what we want, on this one dataset*.

The thing it directly measures is "do your features spread across the drawer labels." SAE features do; PCA features don't; the score sees that. Whether spreading-across-drawers and being-a-concept are the *same thing* or just correlated here — I genuinely don't know. I can imagine features that spread beautifully and mean nothing.[^8]

The other thing I'll admit is that *computing* the score gets hard fast. The drawer contents are conditional entropies, and once you're conditioning on more than a dozen binary features the textbook estimator falls over. I have a workaround that brackets the answer but doesn't pin it down. That's the part where this stops being a Sunday afternoon and starts being a research program.

What I haven't touched at all: the paper's actual theorems. Uniqueness — two good filings agree — is the whole point, and I haven't checked it on anything. I also haven't tried using the score as a *training* objective rather than an eval. Both feel like the obvious next things, and both feel like more than I can fit in this post.

But I'll take "the score moved, in the direction the theory predicted, on real text, and auto-interp agreed." That's more than I expected to get out of forty pages of lattice theory.

[^8]: I actually found one: ICA features spread across drawers *more* uniformly than SAE's, but auto-interp can't make sense of them. I went down a fairly long rabbit hole on whether ICA secretly wins. It doesn't — the apparent win was an estimation artifact — but the fact that it *could have* is the thing that keeps me from claiming the score measures concepts.

---

*[closing line — placeholder for something in the "drawers are many" register]*
