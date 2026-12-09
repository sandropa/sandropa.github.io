---
title: Forecasting Brain Activity with Timestral
date: 2026-11-16
status: draft
description: A pretrained time-series model, with no training on brain data, forecasts single neurons in the zebrafish brain better than the best published model on ZAPBench.
---
{% assign repo = "https://github.com/sandropa/forecasting-neural-activity" %}

Can a general-purpose time-series model forecast what a single neuron will do 30 seconds from now, without being
trained on the recording?
I tried this on ZAPBench, a benchmark of whole-brain activity in larval zebrafish. The recording follows 71,721
neurons for two hours, with a snapshot of the whole brain, a frame, every 0.914 seconds. That is 7,879 frames in
total. The task is to forecast the next 32 frames, about 29 seconds, for every neuron.

I used Timestral-209M, a pretrained forecasting model from Mistral AI. It is a patch-based transformer that attends
both across time and across the variables of a multivariate series. Most of its training data was synthetic time
series. Its forecasts have a lower average error than every published model on the benchmark, including a UNet that
was trained on the full 3D video of the brain. The benchmark has two settings, and the result holds in both. With
four minutes of history, the error is 1.8% lower than the UNet's. With four seconds of history, it is 1.2% lower.

A main advantage of Timestral is that its forecasts are probabilistic. For every step ahead, it predicts a set of
quantiles instead of a single value. On ZAPBench these quantiles are well calibrated, while the published models give
only point forecasts. The code is on [GitHub]({{ repo }}).

<figure>
{% include figures/timestral-fig1.svg %}
<figcaption><b>Figure 1.</b> Forecasting one neuron 29 seconds ahead, during a stimulus condition that none of the
models saw in training. The black line is the neuron's recorded activity, and the blue line is our forecast, with
shaded bands showing its uncertainty. The other lines are the forecasts of the published models. Our forecast follows
the sharp rise closely, while all published models underestimate it. This is one of the clearest examples. Average
results are in Table&nbsp;1. The neuron is number 40296 in the ZAPBench data, and the forecast starts at frame 3380,
about 51 minutes into the recording.</figcaption>
</figure>

## Benchmark

ZAPBench is a two-hour recording of a larval zebrafish brain, made with a light-sheet microscope
(Lueckmann et al., 2025). During the recording, the fish sees nine visual stimulus conditions, one after another. Each condition is split in time into
training (70%), validation (10%) and test (20%) data. One condition, taxis, is held out completely. It appears only
as test data (Figure&nbsp;2).

The task is to forecast the next 32 frames of every neuron, which is about 29 seconds. The benchmark has two
settings. In the first, a model sees the last 256 frames, about four minutes. In the second, it sees only the last 4
frames, 3.7 seconds. The score is the mean absolute error. It is averaged over the 32 steps and over all conditions
except taxis. Taxis is scored on its own.

All published models were trained on the training data. They are a linear model, three time-series models (TSMixer,
Time-Mix and TiDE) and a UNet that forecasts from the 3D video of the brain (Immer et al., 2025). The UNet is the
strongest of them in both settings.

<figure>
{% include figures/timestral-fig3.svg %}
<figcaption><b>Figure 2.</b> The whole two-hour recording of neuron 40296, the neuron from Figure&nbsp;1. The
recording consists of nine stimulus conditions, separated by vertical lines. Each one is split in time into training,
validation and test data, shown by the background colours. Taxis, the fourth stretch, is held out completely and is
test data only.</figcaption>
</figure>

## Method

Timestral takes a multivariate time series, forecasts all its variables jointly, and returns 21 quantiles for every
step ahead. It accepts missing values. Mistral AI pretrained it on synthetic series first, then on a mix of real and
synthetic series (Mistral AI, 2026).

A single neuron's trace is noisy, and its own past says little about its future. So the model gets two kinds of
extra information.

### PCA components

Neurons do not act alone. Large groups of neurons share much of their activity. Principal component analysis (PCA)
over all 71,721 neurons finds these shared patterns. The first four components explain 37% of the variance
(Figure&nbsp;3). For each neuron, Timestral forecasts the neuron's trace together with the scores of the top
components. The components give it a cleaner view of the state of the whole brain. Only the neuron's forecast is
kept. The PCA uses training frames only.

<figure>
{% include figures/timestral-fig2-head.svg %}
<video id="f2-video" src="{{ '/assets/video/timestral-components-3d.mp4' | relative_url }}"
       poster="{{ '/assets/images/timestral-components.png' | relative_url }}"
       autoplay muted loop playsinline aria-label="Brain maps of the four components, slowly rocking side to side: each of the 71,721 neurons as a dot, red where it rises with the component and blue where it falls"
       style="width: 100%; display: block; mix-blend-mode: multiply;"></video>
<script>if (matchMedia("(prefers-reduced-motion: reduce)").matches) { var v = document.getElementById("f2-video"); v.removeAttribute("autoplay"); v.pause(); }</script>
{% include figures/timestral-fig2-time.svg %}
<figcaption><b>Figure 3.</b> The first four PCA components of brain-wide activity, which the model receives next to
each neuron. Top: every dot is one of the 71,721 neurons, seen from above while the brain rocks gently from side to
side to show its depth. Each neuron is coloured by its weight in the component: red for positive, blue for negative
and grey near zero. The four components explain 17%, 11%, 6% and 3% of the variance. Bottom: each component's score
over the two-hour recording. The bands mark the nine stimulus conditions, in order: gain, dots, flash, taxis,
turning, position, open loop, rotation and dark.</figcaption>
</figure>

### Training prompt

The published models learned from the training data. Timestral can use that data too, without training, if the data
is part of its input. So I put a prompt in front of the benchmark's context: the last 768 training frames of the same
stimulus condition. Between the prompt and the context there are 32 missing frames. This gap is as long as the
forecast. It keeps the model from reading the prompt and the context as one continuous stretch.

The method does not use condition labels. It recognises the condition from brain activity. It compares the PCA
scores of the context with the training frames of each condition and picks the closest one. For the eight training
conditions, it picks the right condition for every test window. Taxis has no training data, so it gets the most
similar condition, which is flash (Figure&nbsp;4). Validation data set the number of components to 48.
Algorithm&nbsp;1 sums up the method.

<figure>
{% include figures/timestral-fig4-head.svg %}
<video id="f4-video" src="{{ '/assets/video/timestral-method-taxis.mp4' | relative_url }}?v=11"
       poster="{{ '/assets/images/timestral-method-taxis-poster.png' | relative_url }}?v=11"
       autoplay muted loop playsinline aria-label="Animation: the forecast for neuron 40296 moving through the held-out taxis condition, with a prompt taken from the flash condition"
       style="width: 100%; display: block; mix-blend-mode: multiply;"></video>
<script>if (matchMedia("(prefers-reduced-motion: reduce)").matches) { var v4 = document.getElementById("f4-video"); v4.removeAttribute("autoplay"); v4.pause(); }</script>
<figcaption><b>Figure 4.</b> The forecast for neuron 40296 moving through the held-out taxis condition, which has
no training data. Top: the flash condition on the left and taxis after the dotted line, coloured by training,
validation and test data. The black box is the moving window of the last 256 frames, and the blue line is the
forecast with its 90% interval. The model recognises flash as the most similar known condition from brain activity
alone. So the prompt comes from flash's training data (dark, left) and stays the same for every forecast. Bottom: the
model's input at that moment. It is the prompt, a gap of missing values and the last 256 frames (black box), each
with the neuron and the PCA components (1 to 3 and 48 are shown). On the right is the forecast with its 50% and 90%
intervals, against what actually happened (grey). The model also forecasts the components themselves (dotted blue).
These forecasts are a by-product and are not used. The animation shows every forecast moment of the taxis test
period.</figcaption>
</figure>

<div class="algorithm">
<p class="algo-title"><b>Algorithm 1.</b> Forecasting from four minutes of history</p>
<pre class="algo"><i>P</i> <span class="arr">⟵</span> top 48 PCA components of all neurons (training frames)

<b>for each</b> neuron and moment <i>t</i>:
    context <span class="arr">⟵</span> frames <i>t</i>−256 … <i>t</i>−1           <span class="c">benchmark input</span>
    <i>c</i>       <span class="arr">⟵</span> condition whose training <i>P</i> best matches context
    prompt  <span class="arr">⟵</span> last ≤ 768 training frames of <i>c</i>
    gap     <span class="arr">⟵</span> 32 missing frames
    input   <span class="arr">⟵</span> the neuron and <i>P</i> over prompt, gap, context
    <i>q</i>       <span class="arr">⟵</span> Timestral(input, 32 frames)  <span class="c">quantiles 5% … 95%</span>
    <b>return</b> the neuron's median and intervals from <i>q</i></pre>
</div>

## Results

### Long context (256 frames)

I scored the method on 1,000 random neurons that were not used for any choice of the method, on every 8th test
window. Running Timestral on all 71,721 neurons and all windows would take weeks on a laptop GPU. The published
models released their test forecasts, so every model is scored on exactly the same neurons and moments. Some models
released several training seeds. For these, each seed is scored on its own and the errors are averaged, as in the
benchmark.

Table&nbsp;1 shows the result. Our forecast has the lowest error at every distance ahead. On average, its error is
1.8% below the UNet's. The 95% bootstrap interval over neurons is 1.4% to 2.2%. Our forecast is better than the
UNet's for 68% of the neurons, and in all nine conditions (Figure&nbsp;5 and Table&nbsp;2). On taxis, the held-out
condition, its error is 2.8% lower.

| model | 0.9 s | 7 s | 29 s | average | taxis |
|---|---|---|---|---|---|
| **ours (zero-shot)** | **0.0178** | **0.0225** | **0.0252** | **0.0235** | **0.0268** |
| UNet | 0.0183 | 0.0230 | 0.0258 | 0.0239 | 0.0275 |
| TSMixer | 0.0187 | 0.0231 | 0.0257 | 0.0240 | 0.0274 |
| Time-Mix | 0.0187 | 0.0230 | 0.0258 | 0.0241 | 0.0275 |
| TiDE | 0.0187 | 0.0231 | 0.0257 | 0.0241 | 0.0574 |
| linear | 0.0193 | 0.0243 | 0.0276 | 0.0255 | 0.0286 |

<p class="caption"><b>Table 1.</b> Forecast error with four minutes of history (mean absolute error, lower is better).
The first three columns are single steps, 0.9, 7 and 29 seconds ahead. The fourth is the average over all 32 steps.
These four columns are averaged over all stimulus conditions except taxis. The last column is taxis, the held-out
condition, averaged over all 32 steps. The scores use 1,000 random neurons that were not used for any choice of the
method, and every 8th test window. Every model is scored on the same neurons and the same moments.</p>

Both extra inputs matter. On an earlier sample of 100 neurons, the prompt lowered the error by 3.3%. On a sample of
50 neurons, adding 8 components lowered the error by 3.5%. Without components, the neuron and the prompt alone came
within 1% of the UNet. More components helped a little more.

<figure>
{% include figures/timestral-fig4.html %}
<figcaption><b>Figure 5.</b> Forecast error at every step ahead, from 0.9 to 29 seconds, with four minutes of history
(same 1,000 neurons as Table&nbsp;1, mean absolute error, lower is better). The buttons choose the stimulus condition.
The default is the average over all conditions except taxis, where our forecast has the lowest error at every step.
For every model, the error grows with the distance into the future.</figcaption>
</figure>

{% include figures/timestral-table2.html %}
<p class="caption"><b>Table 2.</b> Forecast error per stimulus condition and forecast distance, as ours / the
published model chosen below the table (mean absolute error, same 1,000 neurons as Table&nbsp;1). The first three columns are
single steps. The last is the average over all 32 steps, from 0.9 to 29 seconds. The lower error in each cell is in
bold.</p>

### Short context (4 frames)

With only 4 frames, the task is much harder. Four frames say little about the state of the brain, and nothing about
the slow changes of the last minutes. Here the trained models have an advantage. They learned typical patterns from
the training data and can recognise them from very little input. Figure&nbsp;6 shows two moments of the neuron from
Figure&nbsp;1. In the first, our forecast follows a step up that the published models miss. In the second, no model
foresees the large rise.

<figure>
{% include figures/timestral-figB1.svg %}
<figcaption><b>Figure 6.</b> The same neuron as in Figure&nbsp;1, but now every model sees only the last 4 frames,
3.7 seconds (thick line before the dotted "now"), and forecasts the next 29 seconds. Top: a step up in the taxis
condition (frame 3701). Our forecast follows it closely, while the published models stay flat or react too late. Our
intervals are wide, as they should be with so little to go on. Bottom: the moment of Figure&nbsp;1, about 5 minutes
earlier. With so little history, no model foresees the large rise. The UNet, which sees the whole brain volume, gets
partway, and our intervals do not cover the rise.</figcaption>
</figure>

The prompt matters even more here. On validation data, Timestral without a prompt had about 25% higher error than
with one. I tried two kinds of prompt.

The *condition prompt* is the prompt from before. It shows recent training data of the recognised condition. With 4
frames, recognising the condition is harder, and validation preferred a shorter prompt of 384 frames.

The *retrieval prompt* shows similar moments instead. It finds the 16 moments in the training data whose last 4
frames of brain activity are closest to the current 4 frames, measured on 48 PCA components. Each moment is shown
with its 4 frames and the 32 frames that came after them. Gaps of missing values separate the moments. The most
similar moment comes last, right before the context. Weather forecasting uses the same idea, the method of
analogues.

The two prompts carry different information. The condition prompt shows the current regime. The retrieved moments
show what happened next in similar situations. Putting both prompts into one input did not combine them. The forecast
followed the block closest to the context. Averaging the two forecasts worked better. Our forecast is the mean of the
two medians and of each pair of quantiles (Figure&nbsp;7 and Algorithm&nbsp;2).

<figure>
{% include figures/timestral-figB.svg %}
<figcaption><b>Figure 7.</b> Three moments of neuron 40296, forecast from only the last 4 frames (dark line before
the dotted "now"). Left: the forecast with the condition prompt. Middle: the forecast with the 16 most similar
moments from the training data. Right: their average, which is our forecast. Shading shows each forecast's 50% and
90% intervals. The black line is what happened. The red line is the UNet's forecast from the same 4 frames (one
released model), repeated in every panel for comparison. Top (taxis): the activity falls and stays low. The
condition prompt gets it right, the retrieved moments expect it to come back up, and the average lands in between.
Middle (flash): a sharp rise after 20 seconds. The retrieved moments time it right, and the condition prompt is late.
Bottom (taxis): a step up. The condition prompt expects nothing and the retrieved moments expect too much, while the
average follows the step closely. Averaging gives up some accuracy when one prompt is clearly right, and gains when
neither is.</figcaption>
</figure>

<div class="algorithm">
<p class="algo-title"><b>Algorithm 2.</b> Forecasting from four seconds of history</p>
<pre class="algo"><i>P</i> <span class="arr">⟵</span> top 48 PCA components of all neurons (training frames)

<b>for each</b> neuron and moment <i>t</i>:
    context <span class="arr">⟵</span> frames <i>t</i>−4 … <i>t</i>−1             <span class="c">benchmark input</span>
    <i>c</i>       <span class="arr">⟵</span> condition whose training <i>P</i> best matches context
    prompt₁ <span class="arr">⟵</span> last 384 training frames of <i>c</i>
    <i>m</i>₁…<i>m</i>₁₆  <span class="arr">⟵</span> training moments whose last 4 frames of <i>P</i> best match context
    prompt₂ <span class="arr">⟵</span> each <i>m</i> with its 4 frames and next 32, most similar last
    <i>q</i>₁, <i>q</i>₂  <span class="arr">⟵</span> Timestral on the neuron and top 8 of <i>P</i>,
              over prompt₁ or prompt₂, a gap of 32 missing frames, context
    <b>return</b> median and intervals from (<i>q</i>₁ + <i>q</i>₂) / 2   <span class="c">quantiles averaged</span></pre>
</div>

I scored this on 1,000 new neurons, 100 from each tenth of the neurons by difficulty. I fixed all settings
beforehand, on 10 development neurons and validation data. Table&nbsp;3 shows the result. On average, our error is
1.2% below the UNet's, with a 95% interval of 0.7% to 1.6%. On taxis it is 1.6% lower. Our forecast is better than
the UNet's in six of the nine conditions, and worse in gain, turning and rotation. The UNet is better for the first
5 seconds, and our forecast is better after that (Figure&nbsp;8). Each prompt alone does worse than the UNet. Only
their average beats it.

| model | 0.9 s | 7 s | 29 s | average | taxis |
|---|---|---|---|---|---|
| **ours (zero-shot)** | 0.0191 | **0.0255** | **0.0297** | **0.0268** | 0.0299 |
| UNet | **0.0186** | 0.0258 | 0.0298 | 0.0271 | 0.0304 |
| TSMixer | 0.0203 | 0.0267 | 0.0321 | 0.0288 | **0.0292** |
| Time-Mix | 0.0203 | 0.0271 | 0.0342 | 0.0299 | 0.0308 |
| TiDE | 0.0200 | 0.0263 | 0.0319 | 0.0285 | 0.0657 |
| linear | 0.0205 | 0.0278 | 0.0365 | 0.0312 | 0.0319 |
| *condition prompt alone* | 0.0190 | 0.0260 | 0.0296 | 0.0273 | 0.0307 |
| *retrieval prompt alone* | 0.0199 | 0.0268 | 0.0315 | 0.0282 | 0.0308 |

<p class="caption"><b>Table 3.</b> Forecast error with four seconds of history, with the same columns as
Table&nbsp;1. The scores use 1,000 new neurons, 100 from each tenth of the neurons by difficulty, and every 8th test
window. The lowest error among the six models in each column is in bold. The last two rows are the two halves of our
forecast on their own.</p>

<figure>
{% include figures/timestral-fig8.html %}
<figcaption><b>Figure 8.</b> Forecast error at every step ahead with four seconds of history (same 1,000 neurons as
Table&nbsp;3, mean absolute error, lower is better). The buttons choose the stimulus condition. On average, the UNet
is better for the first 5 seconds, and our forecast is better from then on.</figcaption>
</figure>

### Calibration

Timestral forecasts quantiles, so every forecast comes with central intervals, such as the 50% interval between the
25% and 75% quantiles. The published models give point forecasts.
Table&nbsp;4 checks the quantiles. For each forecast quantile, it shows the share of actual values below it. For a
perfect forecaster the two numbers are equal, and in both settings they are close. With four minutes of history, the
50%, 80% and 90% intervals contain the actual value 50.1%, 80.8% and 90.9% of the time. With four seconds, they
contain it 50.7%, 81.2% and 91.2% of the time. Averaging the two forecasts kept the calibration.

| forecast quantile | 4 minutes of history | 4 seconds of history |
|---|---|---|
| 5% | 4.9% | 4.0% |
| 10% | 10.5% | 9.2% |
| 25% | 27.3% | 25.3% |
| 50% (median) | 53.1% | 51.3% |
| 75% | 77.4% | 76.1% |
| 90% | 91.3% | 90.5% |
| 95% | 95.7% | 95.2% |

<p class="caption"><b>Table 4.</b> How well calibrated our forecasts are. For each forecast quantile, the share of
actual values that fell below it, averaged over all 32 steps. At single steps from 0.9 to 29 seconds ahead, the
shares stay within about one percentage point of these averages. The neurons are the same as in Tables&nbsp;1 and 3.</p>

### Combining with the UNet

Our forecast and the UNet's come from very different models. One is a pretrained sequence model that sees one neuron
and a summary of the brain. The other is a network trained on the 3D video. If our forecast holds information that
the UNet's lacks, their average should beat both. Table&nbsp;5 compares what helps the UNet
most. Averaging our forecast with the UNet's lowers the UNet's error by 2.6% with four minutes of history and by 3.5%
with four seconds. That is more than averaging three UNet seeds, and more than adding TSMixer. The best weight for our
forecast in this average is 0.65 with four minutes and 0.55 with four seconds. These weights were fit on the test
data, so they only describe the result. Both forecasts contribute.

| added to one UNet | 4 minutes of history | 4 seconds of history |
|---|---|---|
| a second UNet seed | −0.8% | −1.8% |
| two more UNet seeds | −1.0% | −2.5% |
| TSMixer | −1.5% | −0.4% |
| **ours** | **−2.6%** | **−3.5%** |

<p class="caption"><b>Table 5.</b> Change in the UNet's error when its forecast is averaged with other forecasts,
with equal weights (all conditions except taxis, same neurons as Tables&nbsp;1 and 3). For the single UNet, each of
its three released seeds is used in turn, and the results are averaged.</p>

## Related work

ZAPBench was introduced by Lueckmann et al. (2025), and Immer et al. (2025) showed that forecasting from the raw
video, with the UNet, beats forecasting from extracted traces. POCO, a model conditioned on the whole population of neurons,
roughly matches the UNet with 4 frames of history. Two automated research systems also report ZAPBench results with 4
frames of history. The Station reports a small gain over the UNet, and Google's AI system for empirical software also
reports results. Their scores
cover all neurons and windows, so they are not directly comparable with the samples here.

## Limitations

The scores use samples of 1,000 neurons and every 8th test window, not the full benchmark. The bootstrap intervals
show that the samples are large enough to separate our forecast from the UNet's. But the full-benchmark numbers will
differ somewhat.

The method is slow. It runs Timestral once for every neuron and moment. With four minutes of history, one moment
takes about 0.3 seconds per neuron on a laptop GPU, so the whole brain would take hours per moment. The UNet
forecasts the whole brain in one pass.

All results come from one fish and one benchmark. The next steps are to test other recordings, to try smaller
Timestral variants, and to fine-tune Timestral for the 4-frame setting. Short experiments suggested that
fine-tuning can help there.

## Code

The [GitHub repository]({{ repo }}) has all the code. It downloads the data and the released forecasts, runs both
settings and prints the tables in this post. The four-minute setting takes about 17 hours on a laptop GPU (Apple M5
Pro), and the four-second setting about 3 hours.

<details>
<summary>More details</summary>

<p><b>Protocol.</b> All settings were chosen on the validation data, never on the test data. With four minutes of
history, these were the number of components (48) and the prompt length (768). With four seconds of history, they
were the two prompts, their lengths, the number of retrieved moments and the averaging. The test neurons were drawn
after these choices and were not used before. With four seconds of history, they were drawn evenly from ten groups
of neurons by difficulty, measured as the error of a simple forecast (the mean of the last 4 frames) on training
data. Published models are scored with their released test forecasts: the
UNet with its three seeds, and TSMixer, Time-Mix and TiDE with one seed each. The 95% intervals come from 10,000
bootstrap resamples of the neurons.</p>

<p><b>A lesson from validation.</b> With four seconds of history, the retrieval prompt scored better than the
condition prompt on validation. On the test neurons, the order flipped. The average of the two was the best on
both.</p>

<p><b>What did not help.</b> Fine-tuning Timestral on the training data, with four minutes of history, did not beat
the prompt. A prompt with all training frames of the condition did not beat the last 768 frames. Raw neighbouring
neurons as extra inputs did not replace the PCA components. For retrieval, measuring similarity on each neuron's own
trace, on DMD modes or on velocities did not beat plain PCA scores, and neither did shorter or more numerous
retrieved moments. Forecasting cluster centres to speed up whole-brain forecasts was much worse than forecasting each
neuron.</p>
</details>

## References

1. J.-M. Lueckmann et al. [ZAPBench: A Benchmark for Whole-Brain Activity Prediction in Zebrafish](https://arxiv.org/abs/2503.02618). ICLR 2025.
2. A. Immer et al. [Forecasting Whole-Brain Neuronal Activity from Volumetric Video](https://arxiv.org/abs/2503.00073). 2025.
3. Mistral AI. [Timestral: time-series foundation models](https://mistral.ai/news/timestral). 2026. [Code](https://github.com/mistralai/timestral).
4. [POCO: Scalable Neural Forecasting through Population Conditioning](https://arxiv.org/abs/2506.14957). 2025.
5. [The Station](https://arxiv.org/abs/2511.06309). 2025.
6. [An AI system to help scientists write expert-level empirical software](https://arxiv.org/abs/2509.06503). 2025.
