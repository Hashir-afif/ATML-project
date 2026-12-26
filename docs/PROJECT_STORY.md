# The Story of Our Project: Teaching a Computer to Recognise Things It Has Never Seen Drawn That Way

*ATML course project, LUMS. Written so that someone with no background in machine learning can follow what we
did, why, and what we found. Last updated 25 December 2026. A short glossary is at the end.*

---

## Chapter 1: The problem

Imagine teaching a child what a dog, a horse and a guitar look like, using only **photographs, cartoons and
paintings**. Then you hand the child a **pencil sketch** of a dog. Most children will still say "dog". They have
learned what a dog *is*, not just what dog photographs look like.

Computers are surprisingly bad at this. A computer vision model trained on photos, cartoons and paintings often
fails badly on sketches, even though the objects are the same. It quietly learns shortcuts like "dogs have brown
fur texture" that don't survive a change of style.

Each style is called a **domain**. Making a model work on a domain it never saw during training is called
**domain generalization**, or DG. It matters in the real world: a medical model trained on images from one
hospital's scanner has to work on another hospital's scanner, and a self-driving car trained in sunny weather
has to work in fog.

## Chapter 2: The existing idea we built on, "pull similar things together"

A popular approach is to show the model **pairs of images of the same object from different styles**, for
example a cartoon dog and a sketch dog, and tell it: *"these two are the same thing, so represent them
similarly."* Inside the model, every image becomes a list of numbers, a sort of fingerprint. The training pulls
the fingerprints of matching pairs closer together. These matching pairs are called **positive pairs**, and the
technique is called **contrastive learning**.

Some pairs are easy: a photo dog and a painted dog already look alike. Others are **hard**: a photo dog and a
three-line sketch of a dog look nothing alike. Many methods put *extra* effort on the hard pairs, reasoning that
that's where the most learning happens.

## Chapter 3: Our idea, "not every hard pair is worth the effort"

We noticed a weakness in that reasoning. A pair can be "hard" for bad reasons: one of the images is blurry,
oddly cropped, or just a strange drawing. Forcing the model to treat those two as twins might teach it nothing
useful, or even confuse it.

So we asked: **instead of rewarding pairs for being hard, what if we rewarded pairs for being *useful*?**

How do you know whether a pair is useful? We used a trick based on **cross-checking with a third style**:
- At each training step we have three styles available, say photo, cartoon and painting.
- We take candidate pairs from two of them (cartoon and painting).
- We use the third (photo) as a **judge**, which we call the **probe**.
- For each pair we ask: *"if the model learned from this pair, would it get better at recognising objects in the
  judge's style?"* Pairs that help the judge get more weight; pairs that don't get less.
- The roles rotate every step, so each style takes turns being the judge.

Mathematically, "would it help the judge?" is answered by comparing two **gradients**, the directions in which
learning would change the model. If learning from the pair pushes the model in the same direction as learning
the judge's examples does, the pair is predicted to help. We called the method **Transfer-Guided Hard Positives
(TGP)**.

We also found a fast way to compute this for all pairs at once instead of one by one, and we tested that the shortcut gives
exactly the same numbers as the slow way.

## Chapter 4: How we tested it

**The dataset: PACS.** A standard benchmark with about 10,000 images of **7 objects** (dog, elephant, giraffe,
guitar, horse, house, person) in **4 styles**: **P**hoto, **A**rt painting, **C**artoon and **S**ketch.

**The test: leave one style out.** We train on three styles and test on the fourth, which the model never saw.
We do this four times, so each style gets a turn as the unseen one. Sketch is usually the hardest, because it
has no colour or texture at all.

**The rules of fairness.** All our tuning decisions use only the styles the model trains on. We set aside 20% of
their images as a practice exam, called **validation**. We never peek at the unseen style to make choices; that
would be like a student seeing the final exam questions.

**What we compared against:**
- **ERM:** the plain model with no pair trick at all;
- **SupCon:** all hard pairs treated equally;
- **SupCon-hard:** hard pairs weighted by *how* hard they are, the idea we wanted to beat;
- **PCL:** a published method;
- **L2RW:** a "learning to reweight" method added later.

We also ran two **sanity-check versions of our own method**:
- **TGP-shuffled** uses the same weights but **randomly reassigned** to pairs. If TGP is really picking the right pairs, it must beat this.
- **TGP-same-domain** uses a judge from the *same* style as the pair instead of a different one. If the "different style" part matters, TGP must beat this too.

**Seeds.** Training involves randomness, so we repeat each experiment with 3 different random starting points
("seeds") and average.

## Chapter 5: First experiment, a negative result

To keep things cheap at first, we used a **frozen** model: a big pre-trained image network (ResNet-18) whose
"eyes" stay fixed, with only a small layer on top learning. Each training run took under a minute.

**Result (average accuracy on the unseen style):**

| Method | Accuracy |
|---|---|
| L2RW | 66.6% |
| SupCon-hard | 66.6% |
| TGP-shuffled (random weights!) | 66.1% |
| **TGP (ours)** | **65.9%** |
| SupCon | 65.8% |
| PCL | 65.5% |
| ERM (no pairs) | 65.4% |

**Our method did not win.** Worse, it did not even beat its own shuffled version. When the weights are randomly
reassigned, accuracy is about the same or slightly better. That's the clearest sign the weights weren't carrying
useful information.

**What the negative result told us.** We dug in and found the first culprit. The judge looked at only **32
images** at a time, and its verdicts were nearly **random**. Asking two different groups of 32 images about the
same pair, they agreed on "helps or hurts" only **59%** of the time, where a coin flip gives 50%. With **128**
images they agreed 76% of the time, and with **512** images 87%. We switched to larger judges and carefully re-tuned every
method using only the practice exam. **TGP still didn't win.** So noise wasn't the whole story.

## Chapter 6: Asking an "oracle" why

A good question to ask was: **is our usefulness signal actually right?** To check, we cheated, *for analysis
only*. We peeked at the unseen style and measured each pair's **true** usefulness on it: the **oracle**. Then we
asked how well each scoring method agreed with the truth.

- **Our signal agreed somewhat with the truth** (a correlation of about 0.2, where 0 means no relationship).
- **"How hard is the pair" agreed not at all** (about 0.0). So our basic instinct was right: hardness tells you
  nothing about usefulness.
- **But our signal faded** as training went on, from about 0.4 early to about 0 by the end. Late in training,
  which is when the final model is chosen, it carried no information.
- **And it worked worst exactly on Sketch**, the hardest style.

## Chapter 7: Making it more realistic, full fine-tuning

With the frozen model, every method landed within about 1 point of the plain model. That's a weak test: if the
model's "eyes" can't change, no pair trick can do much. So we switched to **full fine-tuning**, where the whole
network learns. This is much more expensive, about 15–20 minutes per run instead of under a minute.

We tested this on the laptop first. Then, to finish in time, we **split the work across the five team members'
free Kaggle accounts**. Kaggle is a website that lends out free GPU computers for a few hours a week. Each person ran a "shard",
a slice of the runs, and sent back the results, and we checked every shard before merging.

**Result (fine-tuned, 3 seeds, 96 runs):**

| Method | Accuracy |
|---|---|
| ERM (no pairs) | 83.5% |
| **TGP (ours)** | **83.3%** |
| SupCon-hard | 83.2% |
| SupCon | 83.1% |
| PCL | 83.0% |
| L2RW | 83.0% |
| TGP-same-domain | 82.8% |
| TGP-shuffled | 82.7% |

Accuracy jumped from about 66% to about 83% for everyone; Sketch went from 44% to about 77%. But **all eight
methods are within 0.9 points of each other**, and statistical tests say none of the differences are real. TGP
came second and was best on Sketch, but it's tied with the rest. This matches a well-known finding in the field:
a carefully tuned plain model is very hard to beat.

## Chapter 8: A code review, and finding our own mistakes

Before writing up, our code was reviewed carefully, and the review found **six real problems** in our
pipeline. We checked each one ourselves, and all six were genuine. In plain terms:

1. **The judge had seen the answers.** Judge images were also used for training, so the judge wasn't truly independent.
2. **The training pushed apart images that should be together.** Our pair loss accidentally pushed images of the
   *same* object away from each other. By the end of training, **54–87%** of the "push apart" force landed on
   same-object images, when it should have been 0%.
3. **Not every method saw the same training images.** A side effect of how random numbers were drawn. This adds noise, not unfairness.
4. **One sanity check was lopsided.** The same-style judge never used one of the three styles.
5. **The weight limit didn't work.** We meant to cap any pair's weight at 3×. A rescaling step undid the cap, and
   some pairs got **64×**. We confirmed this happened in our real runs.
6. **When no pair looked useful, TGP did the opposite of its intent.** Instead of backing off, it treated all pairs equally.

Finding and fixing these is part of the project. We kept all the old results, labelled "original
implementation", and started a **corrected** set of experiments. Old and corrected numbers are never mixed in
one table, because the training is different.

## Chapter 9: The corrected experiments, what we know so far

**Is the signal about "transfer" at all?** We ran a cleaner test where the judge's style was **never used for
training**. The judge from an unseen style did predict usefulness better on average, but almost entirely when
**Photo** was the unseen style; for Art and Cartoon it made no difference. So the signal is about transfer only
for some combinations of styles.

**Does it still fade?** Yes. Even with the judge properly kept separate, the signal fades to about zero by the
end of training.

**The most important experiment: would even a perfect signal help?** We gave the method the **oracle's perfect
answers**: the true usefulness of every pair on the unseen style. Then we compared it with random answers.

At first we saw no difference at all, and we concluded that weighting pairs can never help. **That conclusion was wrong.** We had
only tested it with the pair trick turned down very low. It was like judging a radio with the volume almost at zero. So we
repeated the test at higher volumes:

| Strength of the pair trick | Perfect answers | Random answers | Difference |
|---|---|---|---|
| 0.03 (what we had used) | 64.9% | 65.4% | no clear difference |
| 0.3 | 66.1% | 64.8% | **+1.3 points** |
| 1 | 68.9% | 65.7% | **+3.2 points** |
| 3 | 69.3% | 66.4% | +2.8 points, but uncertain |

*(This test uses half of the unseen style for the oracle, so these numbers can't be compared with other tables.)*

**So choosing the right pairs can help, once the pair trick is strong enough.** Our own method doesn't manage it, though. At
strength 1, TGP does slightly *worse* than random answers. Its judge, who only knows the training styles, doesn't pick the pairs
that help on the unseen one. One warning: the perfect answers come from peeking at the unseen style, so part of that gain may
simply be the peeking.

**The fair head-to-head, with all mistakes fixed.** With the frozen model (10 seeds), all ten methods land within half a point
of each other. With the fully trained model (3 seeds), TGP comes first with 82.9%, against 81.5% for the plain model, but the
uncertainty is several points wide. So we can't claim a win.

**Can it spot wrong pairs?** We deliberately mixed in pairs showing *different* objects. TGP's usefulness score couldn't tell them
apart from good ones, no better than a coin flip. Simply measuring how different the two images look could.

Two more lessons:
- **The practice exam is a weak guide.** When tuning how strongly to use the pair trick, the practice exam's
  preferences differed by tiny amounts (0.05–0.3 points) and often pointed the wrong way for the real test. The
  corrected tuning keeps choosing the *weakest* setting of the pair trick, exactly where choosing pairs well can't matter.
- **Even identical runs disagree across computers.** A teammate re-ran 13 of our fine-tuned runs on a Kaggle
  GPU, with exactly the same code and settings. None matched our laptop: they differed by **1.9 points** on
  average and up to 6.6. Tiny differences in how two GPUs do arithmetic snowball over 5,000 training steps. That
  (On two computers with the *same* kind of GPU, all 19 repeated runs came out identical.) That
  noise is bigger than the gaps between methods, so small differences in DG tables should be treated with suspicion.

We also tried a second, harder dataset, **Office-Home** (65 object types). TGP beat the plain model there by half
a point, consistently. But we ran it only on the original pipeline, without the sanity-check versions, and
that dataset has so few same-object pairs per batch that the "hard pair" selection doesn't really happen. So we
don't draw conclusions from it.

## Chapter 10: Where we are now (25 December)

**Running tonight:**
- **The perfect-answers test with the fully trained model.** Does the 3-point gain also appear when the whole network learns?
- **Averaging our 96 trained models** into one, to see if a mix beats any single method.

**A side project: "Headroom First".** Can we tell *in advance*, from the training styles alone, whether picking or dropping examples
will help? We test this on a different task: predicting which of two answers people prefer. It's still being checked.

**The answer so far.** Our question was *"when can weighting positive pairs help domain generalization?"* On PACS: only when
the pair trick is strong and we know which pairs really help on the unseen style. Our usefulness score is a better guide than
"hardness", but not good enough to deliver that gain, and with the frozen model the fair way of tuning turned the trick
down to where even perfect answers didn't help. It's a mostly negative result, but we can explain it, and we were open about the mistakes we made and fixed along
the way, including our own wrong conclusion about the perfect answers.

---

## Chapter 11: What the last experiments said (night of 25 December)

We changed our question from *"is our method the best?"* to *"when does this kind of picking help at all, and why does it fail?"*

- **Our method's lead was luck.** With five fresh random starts, our method and plain training end up equal.
- **Even peeking helps only a little.** If the judge may look at the labelled answers of the unseen style, picking gains about 3 points on PACS. Simply
  *studying* those same answers gains 22 points. So picking is a weak way of using good information.
- **Three explanations were wrong.** The method doesn't fail because it prefers "loud" examples. It doesn't fail because it picks pairs and not single images (picking single images is only slightly better on Office-Home). And how well
  the picks point in the judge's direction doesn't tell us how much they help.
- **Does the method secretly copy its judge?** We gave the judge wrong answers. On the text task, the method got worse too, as if it copied. On PACS it hardly
  cared. So this explanation fits only one of the two tasks.
- **One of our own successes disappeared.** Throwing away suspicious examples seemed to gain 5 points when many labels were wrong. But we had tuned the
  learning speed only once. With fair tuning for every method, the gain is gone.

**The answer now:** in our tests, picking examples with a judge from the training styles is no better than picking at random. Before building a smarter judge,
first measure how much a perfect judge could gain.

**The last checks (night of 26 December):**

- **Listening harder to a peeking judge helps more, but still not enough.** With a ten times stronger effect, the gain on PACS grows from 3 to 6 points. Studying the answers still gives 22.
- **The peeking judge doesn't just tell us which objects are common.** When it picks pairs, it really finds useful pairs of the same object. For single images we can't tell.
- **More judges are better than one, but not good enough.** With eight judges the picks agree more with the truth, yet our method is still worse than picking at random on the Reddit task.
- **Why Reddit looked so bad.** With five training subreddits there was almost nothing left to learn: even the right answers for the new subreddit added less than a point. Our method also memorised the judge's
  examples: it did better on those, but worse on new ones from the same subreddits.
- **Our first real gain, with a catch.** With only one training subreddit, a corrected version of our method beat random picking by about 1 point. But gentler weights alone may explain it, and simply training on the judge's examples worked better.
- **The peeking judge needs correct pairs** (Hyder's test). With wrong pairs its gain disappears.
- **Averaging models:** averaging 8 different methods is no better than averaging 8 plain models. The averaging helps, not the variety.

---

## Glossary

| Term | Plain meaning |
|---|---|
| **Domain** | A visual style or source of images (photo, sketch, ...) |
| **Domain generalization (DG)** | Making a model work on a style it never saw in training |
| **Positive pair** | Two images of the same object, usually from different styles |
| **Hard pair** | A positive pair whose images look very different to the model |
| **Contrastive learning** | Training that pulls matching images' fingerprints together and pushes different ones apart |
| **Gradient** | The direction in which learning from some examples would change the model |
| **Probe / judge** | A batch from a third style used to decide whether a pair is useful |
| **TGP** | Our method: weight each pair by how much it is predicted to help the judge's style |
| **Validation ("practice exam")** | Held-aside images from the training styles, used for all tuning choices |
| **Seed** | The random starting point of a run; repeating with several seeds measures luck |
| **Frozen vs fine-tuned** | Only a small top layer learns, vs the whole network learns |
| **Oracle** | Peeking at the unseen style, for analysis only, to measure the true usefulness of pairs |
| **Shuffled control** | Same weights randomly reassigned; tests whether the method picks the right pairs |
| **Kaggle shard** | A slice of the runs done on one team member's free Kaggle GPU |
| **λ (lambda)** | How strongly the pair trick is used relative to normal training |
