# Carver Continuous Signals Benefits

**User:** Anonymous  
**Created:** 9/18/2026 11:28:59  
**Updated:** 9/18/2026 11:53:42  
**Exported:** 9/18/2026 11:57:16  
**Link:** [https://chatgpt.com/c/6aad045a-d2a8-83ed-8532-b552f83f710a](https://chatgpt.com/c/6aad045a-d2a8-83ed-8532-b552f83f710a)  

## Prompt:
18/09/2026 11:28:58

can u explain why carver uses continual signals, and benefits,  doesnt it generate more churn?

## Response:
18/09/2026 11:29:00

I’m going to pin down which “Carver” and what they mean by “continual signals,” then explain the churn trade-off and why they may accept it.

> **14 sites Web consultés**
>
> 
>
> Réfléchi pendant 6s

Yes - your intuition is right: a continuously updated signal can create more *potential* trading, but Carver’s idea is that it does not have to create more *actual churn*, because the position responds to the signal gradually rather than flipping between discrete states.

For Robert Carver, the key distinction is:

- **Binary system:** “MA crossed → buy 1 unit; stop hit → sell 1 unit.”
- **Continuous system:** every new observation produces a forecast, and the forecast determines the desired position size. A stronger positive forecast means a larger long; a weaker forecast means a smaller long; negative means short. You trade only when the target position has moved sufficiently. ([Ten Years](https://tenyears.us/content/robert-carver-elitetrader-post/?utm_source=chatgpt.com))

So imagine:

`forecast:   +20 → +35 → +50 → +42 → +25 → +5 → -10`

A binary system might sit at `+1, +1, +1, +1, +1, +1, -1`, then suddenly reverse.

Carver instead might have something conceptually like:

`position:   +0.4 → +0.7 → +1.0 → +0.84 → +0.5 → +0.1 → -0.2`

That is the real benefit of the continuous approach: **you don't treat “trade” as a separate event from “forecast changed.” The portfolio is continuously expressing the current strength of the evidence.** Carver explicitly says that, in his framework, the concept of an individual trade essentially disappears; he has a target position implied by the forecast and trades when that target changes. ([Top Traders Unplugged](https://www.toptradersunplugged.com/captivate-podcast/ttu90-why-diversification-is-key-ft-robert-carver-author-trader-2of2/?utm_source=chatgpt.com))

And there are several advantages:

**1. Less cliff-edge behavior.**  
With a crossover, a tiny change around the threshold can turn a position on or off. With a continuous rule, a tiny change usually produces a tiny position change. Carver argues this produces smoother portfolio behavior and avoids treating marginal signals as if they were completely different from strong signals. ([Better System Trader](https://bettersystemtrader.com/026-robert-carver/?utm_source=chatgpt.com))

**2. Position size contains information.**  
A forecast of +5 and +50 don't merely say “long”; they imply different conviction and therefore different exposure. Carver's framework scales position size with forecast strength. ([Harriman House](https://www.harriman-house.com/systematic-trading?utm_source=chatgpt.com))

**3. You don't need an arbitrary exit rule.**  
In a discrete strategy you need something like “enter on X, exit on Y.” Carver argues these separate exit rules can become unnecessarily complicated and prone to overfitting. In a continuous system, the forecast itself determines when the position should shrink or reverse. ([Reddit](https://www.reddit.com/r/algotrading/comments/ovbf10?utm_source=chatgpt.com))

But your churn objection is important. **Continuous signals absolutely can increase turnover if you literally trade every tiny forecast change.** Carver explicitly acknowledges that faster-changing rules generate additional turnover and therefore additional costs. ([studylib.net](https://studylib.net/doc/28019199/systematic-trading---robert-carver?utm_source=chatgpt.com))

That is why he adds **position inertia**. In his implementation, you don't trade tiny changes: he recommends waiting until the target position is more than about **10% away from the current position** before trading. His example is essentially: if rounding causes you to bounce between 133 and 134 contracts because the underlying target is moving from 133.48 to 133.52, don't keep trading that one contract. ([studylib.net](https://studylib.net/doc/27524065/robert-carver---systematic-trading--a-unique-new-method-f...?utm_source=chatgpt.com))

So the interesting part is:

**Continuous signal ≠ continuous trading.**

It is:

**continuous signal → continuously changing desired position → selectively executed trades**

That distinction is the whole trick.

And Carver is quite explicit that turnover remains a cost you have to manage. He defines turnover in terms of round trips per year and evaluates whether the expected trading costs are acceptable; he even recommends slowing the system down when the instrument is expensive to trade. ([Quant Wiki](https://asset.quant-wiki.com/pdf/Robert%20Carver%20-%20Systematic%20Trading_%20A%20unique%20new%20method%20for%20designing%20trading%20and%20investing%20systems-Harriman%20House%20%282015%29.pdf?utm_source=chatgpt.com))

So, in a sense, Carver is saying:

> “Don't make the *signal* discrete just to make the *trading* discrete.”

Instead, let the signal carry richer information, then use execution rules to prevent insignificant target changes from becoming costly trades.

The subtle point is that **continuous signals can actually reduce churn relative to a binary threshold system**, despite being recalculated more often, because the binary system tends to make *large* all-at-once changes whenever a threshold is crossed. The relevant quantity isn't “how many times did I calculate the signal?” but **how much position turnover did those signal changes ultimately cause after position inertia and execution costs?** ([Better System Trader](https://bettersystemtrader.com/026-robert-carver/?utm_source=chatgpt.com))

If you're implementing Carver's framework yourself, the clean mental model is:

`price data → forecast → target position → inertia filter → actual trade`

rather than:

`price data → buy/sell signal → trade`

That's also why his framework can look much more “active” mathematically than it actually is in the market.

---

**Sources:**

- [Robert Carver's EliteTrader Post](https://tenyears.us/content/robert-carver-elitetrader-post/?utm_source=chatgpt.com)
- [TTU90: Why Diversification is Key ft. Robert Carver, Author & Trader – 2of2 | Top Traders Unplugged](https://www.toptradersunplugged.com/captivate-podcast/ttu90-why-diversification-is-key-ft-robert-carver-author-trader-2of2/?utm_source=chatgpt.com)
- [Trading Rules and Overfitting: Robert Carver on Building Robust Systems | Better System Trader](https://bettersystemtrader.com/026-robert-carver/?utm_source=chatgpt.com)
- [Systematic Trading by Robert Carver | Harriman House](https://www.harriman-house.com/systematic-trading?utm_source=chatgpt.com)
- [Continuous Positions and Changing Forecasts](https://www.reddit.com/r/algotrading/comments/ovbf10?utm_source=chatgpt.com)
- [Systematic Trading: Designing Trading and Investing Systems](https://studylib.net/doc/28019199/systematic-trading---robert-carver?utm_source=chatgpt.com)
- [Systematic Trading](https://asset.quant-wiki.com/pdf/Robert%20Carver%20-%20Systematic%20Trading_%20A%20unique%20new%20method%20for%20designing%20trading%20and%20investing%20systems-Harriman%20House%20%282015%29.pdf?utm_source=chatgpt.com)

## Prompt:
18/09/2026 11:30:13

but then why not only take strong signals?

## Response:
18/09/2026 11:30:16

Because “strong only” throws away information.

Suppose Carver’s forecast runs from −20 to +20, and position size is proportional to forecast strength.

A strong-signal-only rule might say:

`forecast < +10 → 0`
`forecast ≥ +10 → +1`

That creates a cliff. A forecast of +9.9 gets zero exposure, while +10.1 gets full exposure, even though they contain almost identical information.

Carver’s approach is closer to:

`forecast +2 → small long`
`forecast +6 → larger long`
`forecast +12 → larger still`
`forecast +20 → full long`

The argument is that **forecast strength itself contains useful information about expected return**. So rather than asking “is this signal strong enough?”, he asks “how much exposure does this forecast justify?”

There are three main reasons this matters.

First, moderate signals can still have positive expected value. Imagine, purely illustratively:

- forecast 5 → expected edge +0.05%
- forecast 10 → +0.10%
- forecast 20 → +0.20%

If you only take the 20 signals, you discard all the smaller edges. Individually they're less attractive, but in aggregate they can matter.

Second, requiring a “strong” signal often makes you enter late. A trend might develop like:

`0 → 4 → 8 → 12 → 18`

A strong-only system waits until 12 or 18 before getting involved. A continuous system can build exposure as the evidence accumulates. Likewise, when the trend deteriorates:

`18 → 12 → 7 → 2`

the continuous system naturally reduces the position instead of staying fully invested until some hard exit threshold is crossed.

Third, strong-only systems introduce another parameter: **what counts as strong?** Is it 10? 15? 20? Different thresholds can look great in backtests by accident. Carver generally tries to avoid unnecessary discrete decision points and instead let forecast magnitude translate smoothly into position size.

But there is an important catch: **you absolutely can benefit from filtering weak signals.** If tiny forecasts are mostly noise and trading them creates costs, then trading every small change is stupid. That's why Carver's framework has the separate concept of **position inertia**: don't rebalance for trivial changes in the desired position.

So think of the two ideas separately:

**Signal filter:** “Only trade when the forecast is strong.”  
**Position inertia:** “Even if the desired position changes, don't trade every tiny change.”

Carver generally prefers the second.

That gives you:

`weak signal → small/possibly zero position`
`medium signal → meaningful position`
`strong signal → large position`
`tiny change in any of those → no trade unless the target has moved enough`

The deeper reason is that **“weak” doesn't necessarily mean “worthless.”** It may mean “worth less exposure.”

And that's really the philosophical difference between Carver and a conventional rule-based system:

**Conventional:** “Is the signal good enough to enter?”  
**Carver:** “How much should I be invested given the current strength of the evidence?”

That distinction is especially useful when combining many markets/signals, because a modest positive forecast in one market can still deserve some capital even while a much stronger forecast elsewhere deserves more.

## Prompt:
18/09/2026 11:31:13

but then that means signal strenght is arbitrary no?

## Response:
18/09/2026 11:31:15

> **7 sites Web consultés**
>
> 
>
> A réfléchi deux secondes

Yes - but there’s an important distinction: **the raw signal strength is arbitrary; Carver’s calibrated forecast strength is intended not to be.**

Suppose your trading rule naturally outputs:

`0.2, 0.5, 1.0, 2.0`

Those numbers have no intrinsic meaning. You could multiply everything by 10 and get:

`2, 5, 10, 20`

and the underlying rule would be identical.

Carver explicitly acknowledges this. What matters is choosing a common scale so that forecast magnitudes have the same interpretation across rules and instruments. His convention is to rescale forecasts so their long-run average absolute value is about **10**; consequently +10 means an “average” long forecast, +5 a weaker one, and +20 a very strong one. ([Quant Wiki](https://asset.quant-wiki.com/pdf/Robert%20Carver%20-%20Systematic%20Trading_%20A%20unique%20new%20method%20for%20designing%20trading%20and%20investing%20systems-Harriman%20House%20%282015%29.pdf?utm_source=chatgpt.com))

So there are really two layers:

**1. The trading rule determines the relative signal.**

For example, an EWMAC rule might produce:

`raw signal = trend strength / volatility`

The particular units don't matter.

**2. A forecast scalar puts that signal onto a common scale.**

Carver estimates the historical average absolute value of the raw forecasts and multiplies by a scalar such that:

`E[|forecast|] ≈ 10`

For example, if your raw signal has average absolute value 0.33:

`forecast = raw signal × (10 / 0.33)`

So 0.165 becomes roughly +5, 0.33 becomes +10, etc. Carver specifically recommends doing this scaling based on the distribution of the forecasts, rather than on their trading performance. ([studylib.net](https://studylib.net/doc/28019199/systematic-trading---robert-carver?utm_source=chatgpt.com))

But here's the deeper issue you're getting at:

**Why should +5 really deserve half the position of +10?**

And the answer is: **that assumption is a modelling choice.** It's not a mathematical truth.

Carver is assuming something approximately like:

`expected return ∝ forecast`

at least over the useful range.

That's why a +20 forecast gets twice the exposure of +10.

So your skepticism is valid. The *scale* of the forecast is arbitrary, while the *relationship between forecast magnitude and expected return* is an empirical assumption that needs to be tested.

This is also why Carver caps forecasts at ±20. He explicitly notes that there's relatively little data supporting the idea that extremely high forecasts correspond proportionally to larger future moves. ([Quant Wiki](https://asset.quant-wiki.com/pdf/Robert%20Carver%20-%20Systematic%20Trading_%20A%20unique%20new%20method%20for%20designing%20trading%20and%20investing%20systems-Harriman%20House%20%282015%29.pdf?utm_source=chatgpt.com))

And this leads to a pretty important insight:

**You could absolutely build a system that says “only act on strong signals.”**

You're just making a different assumption:

`forecast < threshold → 0 exposure`

rather than Carver's:

`forecast strength → proportional exposure`

The interesting question isn't really “is Carver's continuous approach right?” It's:

**Does the forecast magnitude contain enough out-of-sample information about future returns to justify scaling exposure continuously, after trading costs?**

That is the empirical question I'd focus on. And it also explains why your original churn concern is important: if the magnitude isn't informative, continuous sizing is basically turning noise into turnover.

---

**Sources:**

- [Systematic Trading](https://asset.quant-wiki.com/pdf/Robert%20Carver%20-%20Systematic%20Trading_%20A%20unique%20new%20method%20for%20designing%20trading%20and%20investing%20systems-Harriman%20House%20%282015%29.pdf?utm_source=chatgpt.com)
- [Systematic Trading: Designing Trading and Investing Systems](https://studylib.net/doc/28019199/systematic-trading---robert-carver?utm_source=chatgpt.com)

## Prompt:
18/09/2026 11:33:44

i see, but then cant we try to find that mathematical truth somehow? respond clearly

## Response:
18/09/2026 11:33:47

Yes. And this is actually the right way to think about it.

The key is that there is no mathematical truth in the number “+10” itself. But there can be a mathematical relationship between the signal and the **conditional expected return**.

Suppose your signal is $s$. The thing we would really like to know is:

$$
E[r_{t+1}\mid s_t=s]
$$

That asks: “When the signal equals $s$, what return do we actually get on average afterward?”

If the data show something like

$$
E[r\mid s] = ks
$$

then Carver’s proportional sizing has a genuine statistical foundation: twice the signal implies twice the expected return.

But perhaps the real relationship is:

$$
E[r\mid s] = k\sqrt{s}
$$

or

$$
E[r\mid s] = k\log(1+s)
$$

or it could flatten completely at high values.

In that case, **linear position sizing is not mathematically justified**. You would want your position size to reflect the empirically estimated relationship instead.

There is an even cleaner way to derive it.

Under a simple mean-variance objective, the optimal position is approximately

$$
w^*(s)=\frac{E[r\mid s]}{\gamma\,Var(r\mid s)}
$$

where $\gamma$ represents your risk aversion.

So the mathematically correct question isn't:

> “Should +10 mean twice as much exposure as +5?”

It is:

> “Given signal $s$, what is the expected return and risk, and therefore what position maximizes my objective?”

That gives you a testable framework.

You could take historical signals and estimate:

$$
s \rightarrow E[r\mid s]
$$

Then check whether the relationship is actually linear, monotonic, nonlinear, or basically noise.

For example:

| Signal | Historical next return |
|---:|---:|
| -20 | -0.30% |
| -10 | -0.16% |
| -5 | -0.07% |
| 0 | 0.00% |
| +5 | +0.06% |
| +10 | +0.13% |
| +20 | +0.25% |

Here, the evidence would be broadly consistent with linear sizing.

But imagine instead:

| Signal | Historical next return |
|---:|---:|
| -20 | -0.12% |
| -10 | -0.10% |
| -5 | -0.04% |
| 0 | 0.00% |
| +5 | +0.05% |
| +10 | +0.08% |
| +20 | +0.09% |

Now the relationship clearly saturates. Giving +20 twice the exposure of +10 would make little sense.

So yes: **you can try to discover the relationship mathematically.** In fact, I'd argue that's more fundamental than simply adopting Carver's ±20 forecast convention.

The catch is that you can never prove the relationship is a permanent mathematical law. You're estimating it from finite historical data, and markets can change. The real goal is therefore:

$$
\boxed{\text{Find } E[r\mid s]\text{ robustly, then size positions from that relationship}}
$$

rather than assuming

$$
\boxed{\text{position} \propto s}
$$

from the beginning.

That's the distinction between **calibrating a signal** and **assuming a signal scale**. Carver largely gives you the latter as a practical framework; the former is where you could do your own research.



---
Powered by [ChatGPT Exporter](https://www.chatgptexporter.com)