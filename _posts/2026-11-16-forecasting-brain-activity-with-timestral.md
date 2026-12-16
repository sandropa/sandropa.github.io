---
title: Forecasting Brain Activity with Timestral
date: 2026-11-16
status: draft
description: Forecasting 29 seconds of activity in individual zebrafish neurons with Timestral-209M. An evaluation of forecast error and prediction intervals on ZAPBench.
---
{% assign repo = "https://github.com/sandropa/forecasting-neural-activity" %}

[ZAPBench](https://arxiv.org/abs/2503.02618) contains two hours of simultaneous recordings from 71,721
neurons in the brain of a larval zebrafish. The forecasting task is to predict the next 29 seconds of
activity for each neuron. The benchmark provides either four minutes or four seconds of recent activity
across the whole brain.

I evaluated Timestral-209M, a pretrained time series model from Mistral AI, on both versions of the task.
For each neuron, the model received its recent activity, a summary of activity across the brain and
examples from the training portion of the recording. The model weights stayed fixed.

The strongest baseline in this comparison was a UNet trained on 3D video of the brain. On samples of
1,000 neurons per setting, Timestral's mean absolute error was 1.8% lower than the UNet's with four
minutes of history and 1.2% lower with four seconds. Timestral also produced prediction intervals.
Its 90% intervals contained 90.9% and 91.2% of the recorded values, respectively.

<figure>
{% include figures/timestral-fig1.svg %}
<figcaption><b>Figure 1.</b> A 29-second forecast for neuron 40296 using four minutes of history. The dotted line marks
the forecast origin at frame 3380. Black shows the recorded activity. Blue shows the Timestral median
(labelled "ours") and its 50% and 90% prediction intervals. The other lines show the baseline forecasts.
This example illustrates a larger difference between models than the average in Table&nbsp;1.</figcaption>
</figure>

## Recording and data split

Lueckmann et al. recorded 7,879 frames with a light-sheet microscope, one frame every 0.914 seconds.
The fish saw nine visual stimuli in succession. Each stimulus defines a separate condition in the benchmark.

For eight conditions, the first 70% of frames form the training set, the next 10% the validation set
and the final 20% the test set. ZAPBench reserves all frames from the remaining condition, *taxis*, for testing.
It reports performance on taxis separately to measure how well models generalise to an unseen stimulus.

<figure>
{% include figures/timestral-fig3.svg %}
<figcaption><b>Figure 2.</b> Activity of neuron 40296 over the full recording. Vertical lines separate the nine
conditions. The background colours indicate the data split. Taxis is the fourth segment and includes
the forecast in Figure&nbsp;1.</figcaption>
</figure>

Each forecast covers 32 consecutive frames. The two settings differ in the length of the input
immediately before the forecast. The long context contains 256 frames (234 seconds) and the short
context contains four frames (3.7 seconds).

## Model and inputs

Mistral AI pretrained [Timestral](https://mistral.ai/news/timestral) on synthetic time series and then
on a mixture of synthetic and real data. The model groups consecutive observations into patches and
applies attention across both time and variables. It forecasts all input series jointly and returns
21 quantiles per variable at each forecast step.

### Brain-wide activity

The input for each forecast includes the activity of one neuron and a small set of time series that
summarise activity across all 71,721 neurons. I computed these series using principal component
analysis (PCA), fitting the components on training frames only.

Each component assigns a weight to every neuron. At each frame, the weighted sum of the centred
activities gives the component score. The first four components account for 37% of the variance.

<figure>
{% include figures/timestral-fig2-head.svg %}
<video id="f2-video" src="{{ '/assets/video/timestral-components-3d.mp4' | relative_url }}"
       poster="{{ '/assets/images/timestral-components.png' | relative_url }}"
       autoplay muted loop playsinline aria-label="Brain maps of the four components, slowly rocking side to side: each of the 71,721 neurons as a dot, red where it rises with the component and blue where it falls"
       style="width: 100%; display: block; mix-blend-mode: multiply;"></video>
<script>if (matchMedia("(prefers-reduced-motion: reduce)").matches) { var v = document.getElementById("f2-video"); v.removeAttribute("autoplay"); v.pause(); }</script>
{% include figures/timestral-fig2-time.svg %}
<figcaption><b>Figure 3.</b> The first four principal components account for 17%, 11%, 6% and 3% of the variance,
respectively. Each dot is a neuron. Red and blue indicate positive and negative weights, and grey indicates
weights close to zero. Below each map is the corresponding time series. The stimuli, in order, are gain,
dots, flash, taxis, turning, position, open loop, rotation and dark.</figcaption>
</figure>

For the 256-frame setting, I selected 48 components on the validation set. Timestral forecasts the
48 component scores and the individual neuron's activity together. Only the neuron's forecast enters
the evaluation.

### Selecting examples from the training set

Timestral also receives an earlier segment of the recording as an example of activity under a similar
stimulus. This segment is the *prompt*. Providing training examples as part of the input allows the
model to adapt its forecast to the recording without updating its weights, a form of in-context learning.

To select the prompt, I compared the recent PCA scores with the training scores for each condition.
The closest match determined which condition supplied the example. The selection procedure had no
access to the test stimulus label.

With 256 frames of recent activity, the procedure identified the correct condition in every test
window for the eight stimuli represented in the training set. For taxis, the closest match was flash.

The prompt contains the last 768 training frames of the selected condition, or all its training frames
if fewer are available. A gap of 32 missing frames separates the prompt from the recent observations.
Timestral accepts missing values, so the two segments can appear in the same input without implying
that they were consecutive in the recording.

<figure>
{% include figures/timestral-fig4-head.svg %}
<video id="f4-video" src="{{ '/assets/video/timestral-method-taxis.mp4' | relative_url }}?v=11"
       poster="{{ '/assets/images/timestral-method-taxis-poster.png' | relative_url }}?v=11"
       autoplay muted loop playsinline aria-label="Animation: the forecast for neuron 40296 moving through the held-out taxis condition, with a prompt taken from the flash condition"
       style="width: 100%; display: block; mix-blend-mode: multiply;"></video>
<script>if (matchMedia("(prefers-reduced-motion: reduce)").matches) { var v4 = document.getElementById("f4-video"); v4.removeAttribute("autoplay"); v4.pause(); }</script>
<figcaption><b>Figure 4.</b> Forecasts for neuron 40296 during taxis. The black box marks the 256 most recent frames.
The prompt stays fixed on the training segment of flash as the forecast advances. The lower panel shows
the input for the neuron and four of the 48 components. Grey shows the subsequent observations.
Dotted blue lines show the component forecasts.</figcaption>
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

## Evaluation

[Immer et al.](https://arxiv.org/abs/2503.00073) trained a UNet on volumetric video of the brain.
In both settings it outperformed the models trained on extracted activity traces. The comparison here
includes that UNet, a linear model, TSMixer, Time-Mix and TiDE.

I used the published forecasts to score every model on the same neurons and test windows. After
selecting the settings on validation data, I sampled 1,000 new neurons for each experiment and
evaluated every eighth test window. The sampling procedure differed between the two experiments.

The error at each step is the absolute difference between the recorded activity and the point forecast.
For Timestral the point forecast is the predicted median. The main score averages the errors over
all 32 steps and the eight conditions with training data. The score for taxis uses the same 32 steps.

The published forecasts include three UNet runs with different random seeds and one run each for
TSMixer, Time-Mix and TiDE. I computed the mean absolute error (MAE) for each UNet run separately
and averaged the three errors. The 95% confidence intervals for relative changes in MAE use 10,000
bootstrap samples drawn with replacement at the neuron level.

## Results with 256 frames of history

On a uniform random sample of 1,000 neurons, Timestral reduced MAE by 1.8% relative to the UNet
(95% bootstrap interval of 1.4% to 2.2%). Timestral had a lower average error for 68% of the neurons.
Averaged over neurons, its error was lower in all nine conditions. The reduction on taxis was 2.8%.

| model | 0.9 s | 7 s | 29 s | average | taxis |
|---|---|---|---|---|---|
| **ours (zero-shot)** | **0.0178** | **0.0225** | **0.0252** | **0.0235** | **0.0268** |
| UNet | 0.0183 | 0.0230 | 0.0258 | 0.0239 | 0.0275 |
| TSMixer | 0.0187 | 0.0231 | 0.0257 | 0.0240 | 0.0274 |
| Time-Mix | 0.0187 | 0.0230 | 0.0258 | 0.0241 | 0.0275 |
| TiDE | 0.0187 | 0.0231 | 0.0257 | 0.0241 | 0.0574 |
| linear | 0.0193 | 0.0243 | 0.0276 | 0.0255 | 0.0286 |

<p class="caption"><b>Table 1.</b> MAE with 256 frames of history. The first three columns report individual forecast
steps. The average covers all 32 steps. These four columns exclude taxis. The final column reports
the 32-step average for taxis alone.</p>

Two smaller experiments measured the contributions of the prompt and the component scores. On
100 neurons, including the prompt reduced MAE by 3.3%. On a separate sample of 50 neurons, adding
eight components reduced MAE by 3.5%. Further components gave smaller improvements. With only the
neuron's own trace and the prompt, Timestral's error was within 1% of the UNet's.

<figure>
{% include figures/timestral-fig4.html %}
<figcaption><b>Figure 5.</b> MAE by forecast step with 256 frames of history. In the default view, which averages
over the eight conditions with training data, Timestral has the lowest error at each step. The controls
show results for individual conditions.</figcaption>
</figure>

{% include figures/timestral-table2.html %}
<p class="caption"><b>Table 2.</b> MAE by condition. Each cell gives the Timestral error followed by the error for
the baseline selected below the table. Bold indicates the lower error.</p>

## Results with four frames of history

With only four recent frames, removing the prompt increased Timestral's validation error by about
25%. I evaluated two ways of selecting examples for this setting. The final prediction averages
the forecasts obtained with each prompt.

<figure>
{% include figures/timestral-figB1.svg %}
<figcaption><b>Figure 6.</b> Four-frame forecasts for neuron 40296 during taxis. The thick black segment before
the dotted line shows the available history. At frame 3701 (top), Timestral predicts the increase
in activity. At frame 3380 (bottom), the rise exceeds its 90% interval. Figure&nbsp;1 shows the
256-frame forecast for the same rise.</figcaption>
</figure>

### Prompt selection

The *condition prompt* uses the same matching procedure as in the 256-frame experiment. With four
frames, the procedure identifies the stimulus less reliably. A shorter prompt of 384 training frames
gave better validation results.

The *retrieval prompt* uses examples selected by similarity to the most recent four frames. I compared
the four frames with training windows of the same length using the first 48 principal components.
For each of the 16 closest matches, the prompt includes the four matching frames and the 32 frames
that followed them. Gaps of missing values separate the examples, with the closest match last.
This approach resembles the method of analogues in weather forecasting.

Both procedures use 48 components for matching. The input to Timestral contains the neuron's own
activity and only the first eight component scores.

When both prompts appeared in a single input, the forecast depended strongly on which prompt came
last. Separate forecasts gave better results. For each step, I averaged the two estimates of each
quantile, including the median.

<figure>
{% include figures/timestral-figB.svg %}
<figcaption><b>Figure 7.</b> Forecasts for neuron 40296 using the condition prompt (left), the retrieval prompt
(centre) and the average of the two (right). Each row shows the same observations in black and the
same UNet forecast in red across all three panels. The rows correspond to taxis, flash and taxis.
Shading indicates the 50% and 90% prediction intervals.</figcaption>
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

### Sampling and forecast error

I used ten development neurons and the validation data to select the settings. For the test sample,
I stratified neurons by forecasting difficulty. The measure of difficulty was the training error of
a baseline that predicts the mean of the last four observations at every future step. I ranked the
neurons by this error and sampled 100 from each decile.

The UNet achieved an MAE of 0.0271. Timestral's error was higher with either prompt alone, at
0.0273 for the condition prompt and 0.0282 for the retrieval prompt. Averaging the two forecasts
reduced MAE to 0.0268, a 1.2% improvement over the UNet (95% bootstrap interval of 0.7% to 1.6%).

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

<p class="caption"><b>Table 3.</b> MAE with four frames of history. The first row reports the combined Timestral
forecast. The final two rows report each prompt separately. Bold indicates the lowest error among
the first six rows in each column.</p>

Timestral had lower MAE than the UNet in six of the nine conditions. The UNet performed better in
gain, turning and rotation. On taxis, Timestral reduced MAE by 1.6% relative to the UNet.
TSMixer had the lowest error on taxis.

<figure>
{% include figures/timestral-fig8.html %}
<figcaption><b>Figure 8.</b> MAE by forecast step with four frames of history. Averaged over the eight conditions
with training data, the UNet had lower error for the first five seconds. Timestral had lower error
at the remaining steps.</figcaption>
</figure>

## Calibration

The published baselines provide point forecasts. Timestral also estimates quantiles, which define
prediction intervals for each step. For example, the central 50% interval extends from the predicted
25th percentile to the predicted 75th percentile.

I assessed calibration by measuring the fraction of recorded values below each predicted percentile.
For a calibrated 25th percentile, approximately 25% of observations should fall below the estimate.

| forecast quantile | 4 minutes of history | 4 seconds of history |
|---|---|---|
| 5% | 4.9% | 4.0% |
| 10% | 10.5% | 9.2% |
| 25% | 27.3% | 25.3% |
| 50% (median) | 53.1% | 51.3% |
| 75% | 77.4% | 76.1% |
| 90% | 91.3% | 90.5% |
| 95% | 95.7% | 95.2% |

<p class="caption"><b>Table 4.</b> Percentage of recorded values below each predicted quantile, averaged over the 32
forecast steps. Results at individual steps were within about one percentage point of these averages.
The samples are the same as in Tables&nbsp;1 and 3.</p>

With 256 frames of history, the central 50%, 80% and 90% intervals covered 50.1%, 80.8% and 90.9%
of observations, respectively. With four frames, coverage was 50.7%, 81.2% and 91.2%. These figures
measure coverage at individual steps. They do not measure how often an entire 32-frame trajectory
stayed inside the bands.

The central intervals had close to their nominal coverage even when the two tails differed. For
example, with 256 frames of history, 27.3% of observations fell below the central 50% interval and
22.6% fell above it. The recorded value fell below the median forecast 53.1% of the time.

## Combining Timestral and UNet forecasts

I compared several ways to reduce the error of a single UNet run by averaging its predictions with
other forecasts. Each combination gave equal weight to all forecasts. I repeated the comparison
with each of the three UNet runs as the starting point and averaged the results.

| added to one UNet | 4 minutes of history | 4 seconds of history |
|---|---|---|
| a second UNet seed | −0.8% | −1.8% |
| two more UNet seeds | −1.0% | −2.5% |
| TSMixer | −1.5% | −0.4% |
| **ours** | **−2.6%** | **−3.5%** |

<p class="caption"><b>Table 5.</b> Relative change in MAE compared with a single UNet run. Negative values indicate
a reduction in error. The comparison uses the samples in Tables&nbsp;1 and 3 and excludes taxis.</p>

Averaging Timestral with one UNet reduced MAE by 2.6% with 256 frames of history and 3.5% with
four frames. Averaging three UNet runs reduced MAE by 1.0% and 2.5%, respectively.

In a separate analysis, the weights on Timestral that minimised MAE were 0.65 and 0.55 for the
two settings. I estimated these weights on the test data, so Table&nbsp;5 reports only the
equal-weight comparisons.

## Scope of the results

The comparisons apply to the sampled neurons and every eighth test window. The bootstrap intervals
estimate variation due to neuron selection within a single recording. All 71,721 neurons came from
one fish, so these results cannot establish how well the method generalises to other animals.

Several other studies report results for the four-frame task. [POCO](https://arxiv.org/abs/2506.14957)
conditions its forecasts on the full population of neurons and roughly matches the UNet.
[The Station](https://arxiv.org/abs/2511.06309) reports a small improvement over the UNet.
[Google's work on automated empirical research](https://arxiv.org/abs/2509.06503) also includes
ZAPBench. Those studies evaluated all neurons and windows, which limits direct comparison with
the sample estimates here.

Computational cost limits the use of Timestral for whole-brain forecasts. With 256 frames of
history, one forecast takes about 0.3 seconds per neuron on an Apple M5 Pro GPU. At that rate,
forecasting the next 29 seconds for all 71,721 neurons would take about six hours. The UNet
forecasts the entire brain in one pass.

Further experiments could test smaller Timestral models and evaluate the method on other recordings.
Preliminary fine-tuning experiments suggested a reduction in error for the four-frame task.
All Timestral results reported here use the original pretrained weights.

## Code

The [GitHub repository]({{ repo }}) contains the code to download the recording and baseline
forecasts, run both experiments and reproduce the tables. On an Apple M5 Pro GPU, the 256-frame
experiment took about 17 hours and the four-frame experiment took about three hours.

## References

1. J.-M. Lueckmann et al. [ZAPBench: A Benchmark for Whole-Brain Activity Prediction in Zebrafish](https://arxiv.org/abs/2503.02618). ICLR 2025.
2. A. Immer et al. [Forecasting Whole-Brain Neuronal Activity from Volumetric Video](https://arxiv.org/abs/2503.00073). 2025.
3. Mistral AI. [Timestral: time-series foundation models](https://mistral.ai/news/timestral). 2026. [Code](https://github.com/mistralai/timestral).
4. [POCO: Scalable Neural Forecasting through Population Conditioning](https://arxiv.org/abs/2506.14957). 2025.
5. [The Station](https://arxiv.org/abs/2511.06309). 2025.
6. [An AI system to help scientists write expert-level empirical software](https://arxiv.org/abs/2509.06503). 2025.
