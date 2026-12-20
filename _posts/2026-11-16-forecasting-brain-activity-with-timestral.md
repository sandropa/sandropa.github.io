---
title: Forecasting Brain Activity with Timestral
date: 2026-11-16
status: draft
description: Forecasting 29 seconds of activity in individual zebrafish neurons with Timestral-209M. An evaluation of forecast error and prediction intervals on ZAPBench.
---
{% assign repo = "https://github.com/sandropa/forecasting-neural-activity" %}

[ZAPBench](https://arxiv.org/abs/2503.02618) is a two-hour optical recording of 71,721 neurons firing simultaneously across the brain of a larval zebrafish. The task is to predict the next 29 seconds of activity for each neuron from either four minutes or four seconds of recent whole-brain history. I evaluated Mistral AI's pretrained time series model, Timestral-209M, on both settings with frozen weights. The evaluation code is in the [GitHub repository]({{ repo }}). Figure 1 shows one 29-second forecast from the four-minute setting for neuron 40296 during the held-out *taxis* condition.

<figure>
{% include figures/timestral-fig1.svg %}
<figcaption><b>Figure 1.</b> A 29-second forecast for neuron 40296 during taxis using four minutes of history. The dotted line marks frame 3380. Black is recorded activity, blue is the Timestral median (labelled "ours") with 50% and 90% intervals, and the other lines are the published baselines.</figcaption>
</figure>

In Figure 1, recorded activity sits near 0.25 at frame 3380, the forecast origin. It stays flat for about six seconds, climbs past 1.0, and turns down at the end of the window. Timestral's median follows the delayed rise and late drop, and its 50% and 90% intervals bracket the trace. Each baseline misses part of the curve. Time-Mix climbs high enough but drops too early, and the other baselines, especially the UNet, underestimate the peak. This single window shows a wider gap between models than the 1,000-neuron average in Table 1.

On test samples of 1,000 neurons per setting, Timestral beat the strongest published baseline, a 3D UNet trained on volumetric brain video. Mean absolute error (MAE) fell by 1.8% relative to the UNet with four minutes of history and by 1.2% with four seconds. Timestral also outputs quantile forecasts. Its central 90% prediction intervals covered 90.9% of recorded values in the four-minute setting and 91.2% in the four-second setting. For each forecast, Timestral took the target neuron's recent activity, a low-dimensional summary of activity across all 71,721 neurons, and an earlier example segment from the training split.

## Recording and benchmark split

Lueckmann et al. captured 7,879 frames on a light-sheet microscope, one frame every 0.914 seconds, while showing nine visual stimuli in sequence. Each stimulus forms one benchmark condition.

Figure 2 plots neuron 40296 over the full 120-minute recording. Its behaviour shifts sharply across stimuli. During *flash* (third segment), it fires in fast, regular high-amplitude pulses. During *taxis* (fourth segment), it fires in slower, wider pulses separated by smaller bumps. Elsewhere, activity stays lower aside from brief spikes at stimulus transitions.

<figure>
{% include figures/timestral-fig3.svg %}
<figcaption><b>Figure 2.</b> Activity of neuron 40296 over the full two-hour recording. Vertical dotted lines mark the nine stimulus conditions, and background shading marks training (blue), validation (orange), and test (green). Taxis is the fourth segment and contains the window in Figure&nbsp;1.</figcaption>
</figure>

For eight of the nine conditions, ZAPBench assigns the first 70% of frames to training, the next 10% to validation, and the final 20% to testing. All frames of *taxis* are held out for testing and scored separately to test generalisation to an unseen stimulus.

Every forecast predicts 32 consecutive frames (29 seconds). The two benchmark settings differ in the length of recent history before the forecast origin. The long-context setting provides 256 frames (234 seconds), and the short-context setting provides 4 frames (3.7 seconds).

## Model inputs and prompt construction

Mistral AI pretrained [Timestral](https://mistral.ai/news/timestral) on synthetic time series and then on a mix of synthetic and real series. The model patches consecutive observations, applies attention across time and variables, forecasts all input series jointly, and returns 21 quantiles per series at every step.

### Summarising whole-brain activity

Because Timestral cannot ingest 71,721 neurons at once, each forecast pairs the target neuron with principal component analysis (PCA) scores fitted strictly on training frames. Each component weights every neuron, and the weighted sum of centred activities at each frame gives its score.

Figure 3 shows the first four components, which account for 37% of the training variance (17%, 11%, 6%, and 3%). In the brain maps, component 1 loads positively across much of the brain, while components 3 and 4 split left and right hemispheres into opposing positive and negative weights. In the time series below, each stimulus drives a distinct response. For example, *turning* (around 60 minutes) produces large periodic waves across all four components, *rotation* (eighth segment) drives rapid oscillations in components 3 and 4, and *dark* (final segment) remains quiet.

<figure>
{% include figures/timestral-fig2-head.svg %}
<video id="f2-video" src="{{ '/assets/video/timestral-components-3d.mp4' | relative_url }}"
       poster="{{ '/assets/images/timestral-components.png' | relative_url }}"
       autoplay muted loop playsinline aria-label="Brain maps of the four components, slowly rocking side to side: each of the 71,721 neurons as a dot, red where it rises with the component and blue where it falls"
       style="width: 100%; display: block; mix-blend-mode: multiply;"></video>
<script>if (matchMedia("(prefers-reduced-motion: reduce)").matches) { var v = document.getElementById("f2-video"); v.removeAttribute("autoplay"); v.pause(); }</script>
{% include figures/timestral-fig2-time.svg %}
<figcaption><b>Figure 3.</b> The first four principal components (17%, 11%, 6%, and 3% of variance). Each dot in the brain maps is a neuron, coloured red for positive weights, blue for negative weights, and grey near zero. Below are the four component scores across the recording. Alternating grey bands mark the nine conditions in order: gain, dots, flash, taxis, turning, position, open loop, rotation, and dark.</figcaption>
</figure>

For the 256-frame setting, validation tuning selected 48 components. Timestral takes 49 parallel inputs (the target neuron and those 48 component traces) and forecasts all 49 together. Only the target neuron's forecast is scored.

### Prompting with training examples

With its weights fixed, Timestral adapts to the recording via in-context learning. Each input starts with a *prompt* drawn from the training split of the condition that best matches recent brain-wide activity.

To choose that condition without reading test labels, I matched the recent PCA scores against each condition's training scores. With 256 frames of history, this rule identified the true stimulus on every test window across all eight seen conditions. For held-out *taxis*, the closest match was *flash*.

The prompt contains the last 768 training frames of the matched condition, or all its training frames if fewer exist. A 32-frame gap of missing values separates the prompt from the recent 256 frames. Timestral accepts missing values natively, so the gap prevents the model from treating the two segments as adjacent in time.

Figure 4 shows this input sliding through *taxis* for neuron 40296. The prompt remains anchored on the *flash* training split while the 256-frame black context box advances through *taxis*. Algorithm 1 states the complete 256-frame procedure.

<figure>
{% include figures/timestral-fig4-head.svg %}
<video id="f4-video" src="{{ '/assets/video/timestral-method-taxis.mp4' | relative_url }}?v=11"
       poster="{{ '/assets/images/timestral-method-taxis-poster.png' | relative_url }}?v=11"
       autoplay muted loop playsinline aria-label="Animation: the forecast for neuron 40296 moving through the held-out taxis condition, with a prompt taken from the flash condition"
       style="width: 100%; display: block; mix-blend-mode: multiply;"></video>
<script>if (matchMedia("(prefers-reduced-motion: reduce)").matches) { var v4 = document.getElementById("f4-video"); v4.removeAttribute("autoplay"); v4.pause(); }</script>
<figcaption><b>Figure 4.</b> Sliding forecasts for neuron 40296 during taxis. The top panel shows the fixed flash prompt and the moving 256-frame context window. The bottom panel shows the neuron and 48 PCA traces across the prompt, 32-frame missing-value gap, and context, followed by joint forecasts for the neuron (solid blue) and components (dotted blue) over recorded activity (grey).</figcaption>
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

## Evaluation protocol

[Immer et al.](https://arxiv.org/abs/2503.00073) trained a 3D UNet on volumetric brain video that beat all trace-based models in both ZAPBench settings. I compared Timestral against the published forecasts of that UNet, TSMixer, Time-Mix, TiDE, and a linear model on identical neurons and test windows.

After selecting prompts and component counts on validation data, I sampled 1,000 new neurons per setting and evaluated every eighth test window. Error at each step is the absolute difference between recorded activity and the point forecast, using Timestral's median as its point forecast. The main score averages MAE over all 32 steps and the eight seen conditions, while *taxis* is averaged over the same 32 steps separately.

The published baselines include three UNet seeds and one run each for TSMixer, Time-Mix, TiDE, and the linear model. I scored each UNet seed individually and averaged the three MAEs. Relative MAE changes carry 95% confidence intervals from 10,000 neuron-level bootstrap resamples.

## Four minutes of history

On a uniform random sample of 1,000 neurons, Timestral achieved an average MAE of 0.0235 versus 0.0239 for the UNet, a 1.8% reduction (95% bootstrap interval from 1.4% to 2.2%). Timestral had lower average error than the UNet on 68% of the sampled neurons.

In Table 1, Timestral has the lowest MAE in every column, from 0.9 seconds through 29 seconds ahead. On held-out *taxis*, its error is 0.0268 versus 0.0275 for the UNet, a 2.8% reduction, while TiDE degrades to 0.0574.

| model | 0.9 s | 7 s | 29 s | average | taxis |
|---|---|---|---|---|---|
| **ours (zero-shot)** | **0.0178** | **0.0225** | **0.0252** | **0.0235** | **0.0268** |
| UNet | 0.0183 | 0.0230 | 0.0258 | 0.0239 | 0.0275 |
| TSMixer | 0.0187 | 0.0231 | 0.0257 | 0.0240 | 0.0274 |
| Time-Mix | 0.0187 | 0.0230 | 0.0258 | 0.0241 | 0.0275 |
| TiDE | 0.0187 | 0.0231 | 0.0257 | 0.0241 | 0.0574 |
| linear | 0.0193 | 0.0243 | 0.0276 | 0.0255 | 0.0286 |

<p class="caption"><b>Table 1.</b> MAE with 256 frames of history on 1,000 uniformly sampled neurons. The first three columns show single horizons, the fourth averages all 32 steps across the eight seen conditions, and the last averages all 32 steps on taxis.</p>

Figure 5 shows MAE across all 32 steps. In the eight-condition average, Timestral stays below every baseline at every horizon. UNet, TSMixer, Time-Mix, and TiDE cluster closely above it, while the linear model sits higher throughout. On *taxis*, TiDE runs off the plotted vertical scale at about 0.057.

<figure>
{% include figures/timestral-fig4.html %}
<figcaption><b>Figure 5.</b> MAE by forecast step with 256 frames of history. In the default eight-condition average, Timestral has the lowest error at all 32 steps. Use the buttons to inspect individual conditions.</figcaption>
</figure>

Table 2 breaks the results down by stimulus. Against the UNet, Timestral lowers the 32-step average in all nine conditions, with the widest margins in *rotation* (0.0260 versus 0.0268), *open loop* (0.0218 versus 0.0225), and *taxis* (0.0268 versus 0.0275). Margins are narrowest in *gain* (where both round to 0.0250 on average, with the UNet edging ahead at 0.9 s and 7 s) and *position* (0.0211 versus 0.0212).

{% include figures/timestral-table2.html %}
<p class="caption"><b>Table 2.</b> MAE by condition with 256 frames of history. Each cell lists Timestral followed by the selected baseline, with the lower error in bold.</p>

Two small ablations isolated the role of the prompt and PCA components. On 100 neurons, adding the prompt cut MAE by 3.3%. On a separate 50 neurons, adding 8 components cut MAE by 3.5%, with smaller gains from additional components. Given only the target neuron's trace and the prompt, Timestral stayed within 1% of the UNet.

## Four seconds of history

When recent history shrinks to 4 frames (3.7 seconds), the prompt matters far more. Removing it raised Timestral's validation MAE by about 25%.

Figure 6 shows two four-frame forecasts for neuron 40296 during *taxis*, where models see only the thick black four-frame segment before the dotted line. At frame 3701 (top), activity rises from near zero to about 0.25 halfway through the window. Timestral tracks the rise onto the plateau, and the recorded trace stays inside its 50% interval across most of the window. The UNet rises later and overshoots past 0.3, TiDE swings below zero, and TSMixer, Time-Mix, and the linear model stay near 0.1.

At frame 3380 (bottom, the same event as Figure 1), four nearly flat frames around 0.25 give no model enough signal to foresee the jump past 1.0. Timestral drifts slightly downward and the observed rise breaks far above its 90% interval, while the UNet rises only to about 0.44 before falling back.

<figure>
{% include figures/timestral-figB1.svg %}
<figcaption><b>Figure 6.</b> Four-frame forecasts for neuron 40296 during taxis. Thick black marks the 4 visible frames (3.7 s), and faded grey shows unseen earlier history. At frame 3701 (top), Timestral tracks the step up. At frame 3380 (bottom, same event as Figure&nbsp;1), the jump past 1.0 exceeds its 90% interval.</figcaption>
</figure>

### Two prompt strategies

Because four frames identify the stimulus less reliably than 256, I built two separate prompts from the training split and averaged their outputs.

- **Condition prompt.** The same 48-component matching rule picks the closest training condition, then takes the last 384 training frames from that condition, which beat 768 frames on validation data.
- **Retrieval prompt.** The 4 recent frames are matched against every 4-frame training window using 48 PCA components. The prompt concatenates the 16 closest windows together with the 32 frames following each match, separated by missing-value gaps with the closest match last, similar to the method of analogues in weather forecasting.

Both prompts match on 48 components but pass only the target neuron and the top 8 components into Timestral. Putting both prompts in one input made forecasts depend heavily on which came last. Running Timestral once per prompt and averaging every predicted quantile (including the median) worked better.

Figure 7 illustrates why the two prompts complement each other across three windows of neuron 40296: *taxis* (top), *flash* (middle), and *taxis* at frame 3701 (bottom). In the top row, the condition prompt (left) follows the decay toward zero while retrieved moments (centre) bend upward too early. In the middle row, the condition prompt misses the timing of the late jump near +22 seconds while retrieved moments catch it. In the bottom row, the condition prompt stays flat and retrieved moments overshoot, so their average (right) lands on the recorded plateau. Algorithm 2 summarises the procedure.

<figure>
{% include figures/timestral-figB.svg %}
<figcaption><b>Figure 7.</b> Four-frame forecasts for neuron 40296 with the condition prompt (left), retrieved moments (centre), and their quantile average (right). Rows show moments from taxis, flash, and taxis (bottom matches frame 3701 in Figure&nbsp;6). Black is recorded activity, red is the UNet, and shading marks 50% and 90% intervals.</figcaption>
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

### Stratified sampling and forecast error

Settings were chosen on ten development neurons and the validation split. To draw the 1,000 test neurons, I ranked all neurons by the training error of a baseline that predicts the mean of the last 4 frames at every future step, then sampled 100 neurons from each decile.

In Table 3, neither prompt beats the UNet's 0.0271 MAE alone. The condition prompt scores 0.0273, and the retrieval prompt scores 0.0282. Averaging both lowers MAE to 0.0268, a 1.2% improvement over the UNet (95% bootstrap interval from 0.7% to 1.6%).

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

<p class="caption"><b>Table 3.</b> MAE with four frames of history on 1,000 difficulty-stratified neurons. The top row gives the combined Timestral forecast. The bottom two rows report each prompt alone. Bold marks the lowest error among the first six rows in each column.</p>

Timestral had lower MAE than the UNet in six of the nine conditions. It trailed in *gain*, *turning*, and *rotation*. On *taxis*, Timestral beat the UNet by 1.6% (0.0299 versus 0.0304), while TSMixer had the lowest error at 0.0292 and TiDE jumped to 0.0657.

Figure 8 plots MAE across all 32 steps. Unlike Figure 5, Timestral and the UNet pull clearly below TSMixer, TiDE, Time-Mix, and the linear model across the whole horizon. In the eight-condition average, the UNet starts ahead at 0.9 seconds (0.0186 versus 0.0191) and stays lower for the first five steps. From step six onward, Timestral crosses below the UNet and keeps the lowest error through 29 seconds, where the two nearly meet (0.0297 versus 0.0298).

<figure>
{% include figures/timestral-fig8.html %}
<figcaption><b>Figure 8.</b> MAE by forecast step with four frames of history. Averaged across the eight seen conditions, the UNet has lower error for the first five steps (about five seconds), and Timestral has lower error for all remaining steps through 29 seconds.</figcaption>
</figure>

## Calibration of prediction intervals

The published baselines give point forecasts only. Timestral also predicts quantiles at each step, which define intervals such as the central 50% band from the 25th to the 75th percentile.

Table 4 reports the percentage of recorded values falling below each predicted quantile on the test samples from Tables 1 and 3, averaged over all 32 steps. Individual steps stayed within about one percentage point of these averages.

| forecast quantile | 4 minutes of history | 4 seconds of history |
|---|---|---|
| 5% | 4.9% | 4.0% |
| 10% | 10.5% | 9.2% |
| 25% | 27.3% | 25.3% |
| 50% (median) | 53.1% | 51.3% |
| 75% | 77.4% | 76.1% |
| 90% | 91.3% | 90.5% |
| 95% | 95.7% | 95.2% |

<p class="caption"><b>Table 4.</b> Percentage of recorded values below each predicted quantile, averaged across all 32 steps on the test samples from Tables&nbsp;1 and 3.</p>

With 256 frames of history, the central 50%, 80%, and 90% intervals covered 50.1%, 80.8%, and 90.9% of recorded values. With four frames, coverage was 50.7%, 81.2%, and 91.2%. These figures measure per-step coverage rather than how often an entire 32-frame trajectory stays inside the band.

Table 4 also reveals a slight upward shift in the predicted quantiles, especially with four minutes of history. Recorded values fell below the median 53.1% of the time, and for the central 50% interval, 27.3% fell below the lower bound while 22.6% fell above the upper bound.

## Combining Timestral and UNet forecasts

Because Timestral forecasts single-neuron traces conditioned on PCA scores while the UNet forecasts 3D volumetric video, I tested equal-weight averages starting from one UNet run. I repeated each pairing across all three published UNet seeds and averaged the relative MAE changes on the eight-condition test samples (excluding *taxis*).

| added to one UNet | 4 minutes of history | 4 seconds of history |
|---|---|---|
| a second UNet seed | −0.8% | −1.8% |
| two more UNet seeds | −1.0% | −2.5% |
| TSMixer | −1.5% | −0.4% |
| **ours** | **−2.6%** | **−3.5%** |

<p class="caption"><b>Table 5.</b> Relative change in MAE compared with one UNet run using equal weights, on the samples from Tables&nbsp;1 and 3 excluding taxis. Negative values indicate lower error.</p>

Pairing one UNet with Timestral cut MAE by 2.6% with four minutes of history and 3.5% with four seconds. This reduction beat both a three-seed UNet ensemble (−1.0% and −2.5%) and a UNet plus TSMixer blend (−1.5% and −0.4%). In a separate check fitted on the test set, the MAE-minimising weights on Timestral were 0.65 (four minutes) and 0.55 (four seconds). Table 5 reports only equal-weight averages because those weights were estimated on test data.

## Scope, related work, and compute cost

All estimates come from 1,000 sampled neurons per setting and every eighth test window. Because all 71,721 neurons come from one larval zebrafish, the bootstrap intervals measure neuron-sampling variation within a single recording and cannot establish generalisation across animals.

Other studies report four-frame ZAPBench results on all neurons and windows, which limits direct comparison with these sample estimates. [POCO](https://arxiv.org/abs/2506.14957) conditions on the full neuron population and roughly matches the UNet. [The Station](https://arxiv.org/abs/2511.06309) reports a small gain over the UNet. [Google's work on automated empirical research](https://arxiv.org/abs/2509.06503) also benchmarks on ZAPBench.

Runtime is the main practical limit for Timestral at whole-brain scale. Because it runs per neuron, a 256-frame forecast takes about 0.3 seconds per neuron on an Apple M5 Pro GPU, or roughly six hours to forecast one 29-second window across all 71,721 neurons. The UNet forecasts the whole brain in one pass.

Next steps include testing smaller Timestral checkpoints, evaluating on other recordings, and fine-tuning. Preliminary fine-tuning suggested lower error on the four-frame task, though every result in this post uses the frozen pretrained weights.

## Code

The [GitHub repository]({{ repo }}) contains code to download the recording and baseline forecasts, run both experiments, and reproduce the tables. On an Apple M5 Pro GPU, the 256-frame experiment took about 17 hours and the four-frame experiment took about three hours.

## References

1. J.-M. Lueckmann et al. [ZAPBench: A Benchmark for Whole-Brain Activity Prediction in Zebrafish](https://arxiv.org/abs/2503.02618). ICLR 2025.
2. A. Immer et al. [Forecasting Whole-Brain Neuronal Activity from Volumetric Video](https://arxiv.org/abs/2503.00073). 2025.
3. Mistral AI. [Timestral: time-series foundation models](https://mistral.ai/news/timestral). 2026. [Code](https://github.com/mistralai/timestral).
4. [POCO: Scalable Neural Forecasting through Population Conditioning](https://arxiv.org/abs/2506.14957). 2025.
5. [The Station](https://arxiv.org/abs/2511.06309). 2025.
6. [An AI system to help scientists write expert-level empirical software](https://arxiv.org/abs/2509.06503). 2025.
