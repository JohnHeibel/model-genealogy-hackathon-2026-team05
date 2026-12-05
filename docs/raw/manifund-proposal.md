[Manifund](https://manifund.com/)
[Home](https://manifund.com/)
[Login](https://manifund.com/login)
About
[People](https://manifund.com/people)
[Orgs](https://manifund.com/orgs)
[Funds](https://manifund.com/funds)
[Newsletter](https://manifund.substack.com/)
104
Model genealogy hackathon
Active[Technical AI safety](https://manifund.com/causes/tais)[AI governance](https://manifund.com/causes/ai-gov)[AI safety advocacy](https://manifund.com/causes/ais-advocacy)
[Henry Castillo](https://manifund.com/henryandrecastillo)
Nov 10, 2026[Grant agreement](https://manifund.com/projects/constellation-model-genealogy-hackathon/agreement)[Project as signed](https://manifund.com/projects/constellation-model-genealogy-hackathon/agreement#as-signed)
Share
$20,000raised of $85,000 goal
2 donors$10,000 min reached
[Sign in to donate](https://manifund.com/login?next=/projects/constellation-model-genealogy-hackathon)

1. [Comments4](https://manifund.com/projects/constellation-model-genealogy-hackathon#comments)
2. [Donations2](https://manifund.com/projects/constellation-model-genealogy-hackathon#donations)
3. [Similar8](https://manifund.com/projects/constellation-model-genealogy-hackathon#similar)

Model genealogy hackathon proposal
We propose running a hackathon at Constellation where participants identify the provenance and genealogy of distilled models.
Motivation

1. Model distillation is a major concern; it may enable open-weight models to catch up to the closed-weight frontier more quickly than otherwise, contributing to race dynamics and the rapid diffusion of dual-use capabilities outside of trusted access programs.
2. Therefore, it would be useful to measure how pivotal distillation is to current open-weight model performance (vs. other from other research efforts or data). This requires measuring the extent of distillation present in these open-weight models.
3. We propose developing methods for assessing the provenance of a distilled model, that is, which teachers have contributed in which amounts to which capabilities.

Details

* Proposed schedule: December 5, 2026 from 8:30am to 8pm in Constellation 6E.
   * 08:30 Breakfast + onboarding
   * 09:00 Introductory talk (speaker TBD, tentatively Joachim Schaeffer)
   * 09:30 Introduction of the task – Hackathon begins
   * 12:30 Lunch break (1hr)
   * 13:30 Hackathon continues
   * 18:30 Dinner break (1hr) – Hackathon finishes and judging begins
   * 19:30 Concluding remarks and awards
* Participants: ~30, with a goal of ⅔ in-network and ⅓ external who are invited by in-network participants/organizers, or selected by application. Teams of 3-5.
* Task details
   * Given a set of models distilled from various teacher models, predict the teachers that each model was distilled from (if any) and, for bonus points, the type of data that was used in distillation. Participants also submit a brief writeup of their methods.
      * We will also provide a training/validation set of models with publicly known distillation recipes to guide method development
   * Awards for best performance, a creativity award, and a judge’s choice award.
* Post-hackathon
   * We will work with hackathon participants to promptly produce a paper and blog post documenting our findings.

Proposed funding request (item: details, estimated $)
GPUs: Distilling models and participant usage, $10,000
OpenRouter credits: Distilling models and participant API usage, $18,000
OpenAI / Anthropic tokens: Participant coding agents and API usage, $100,000
Food: Three meals for 35 people at $150/person, $5,250
Prizes: $3k for the top team, $1k for other tracks, $4,000
Total: $137,250
Additional funding details

* GPUs are for us (the organizers) to set up the challenge by creating our family of distilled models and for participants to use during the challenge. We expect to spend roughly ~150 node-hours for the distillation. For the participants, we plan to rent eight H100 nodes for 12 hours, adding 96 node-hours. At $40/hr, this gives a total of $9,840 for 246 node-hours.
* We plan to generate about ~10B tokens from teacher models for distillation. Estimating the OpenRouter cost from some of our candidate models including Muse Spark Open, Mistral Medium 3.5, Mistral Large 4, Reflection Beam 1.0, and Llama 4 Maverick, we arrive at roughly $10,000 in tokens including fees. Note that datasets will be mixed and reused across student models, so they will see substantially more tokens in aggregate than 10B. We also plan to give $1,000 per team in OpenRouter credits for the day of the challenge, totaling $18,000.
* $100k is about $3k in credits per participant over 10 hours of challenge time. We roughly estimate this to be sufficient for ample Opus/Sol and reasonable Fable/Astra usage (i.e. not /fast maxxing).
* We will provide breakfast, lunch, and dinner for the participants and on-site organizers during the hackathon.
* The prize split is tentative, and we may add to it if we have leftover funds.
* We are in talks with OpenAI and Anthropic for token sponsorship and have raised $10k for the other expenses, we are requesting for the rest of the funding required for this hackathon.
* The current organizers are OpenAI Safety Fellows and Anthropic Fellows: myself (Henry Castillo), Ida Caspary, Johnathan Sun, Shane Arora, Xavier Roberts-Gaal, and Eric Modesitt.

[Comments4](https://manifund.com/projects/constellation-model-genealogy-hackathon#comments)[Donations2](https://manifund.com/projects/constellation-model-genealogy-hackathon#donations)[Similar8](https://manifund.com/projects/constellation-model-genealogy-hackathon#similar)
Comments
[Henry Castillo](https://manifund.com/henryandrecastillo)
about 14 hours ago
Updated to $85k to reflect the current funding amount. $15k from Bluedot and $45k from OpenAI (in tokens) are not accounted for here, leaving a $5k gap.
🌈
donated $10,000
[Joachim Schaeffer (@R40)](https://manifund.com/joachimschaeffer40)
5 days ago
Met the team through serendipity and had multiple conversations with Henry Castillo.
The event organizers are a credible and experienced team of researchers dedicated to make this event happen. The topic is very timely as it matters for detecting distillation (race dynamics, and bad actor uplift), but also in the context of collusion when open weight models are used as monitors.

I've been working on model genealogy/model lineage research earlier this year but didn't have the bandwidth to run all the experiments i wanted to. Hence, I am happy that more people will be able to think about this topic during the hackathon.

R40 Research (https://r40.org/) is supporting this hackathon with $10k. We are a young organization working red-teaming (anti-distillation and more) and will be running related research projects in the future. If this is of interest to you please apply to the hackathon and also feel free to send me a message.
🌈2
[donated $10k through Sunlight Fund](https://manifund.com/funds/sunlight)
[Austin Chen](https://manifund.com/Austin)
12 days ago
I've just spoken to Henry Castillo (meeting notes [here](https://manifoldmarkets.notion.site/Henry-Castillo-Genealogy-Hackathon-42154492ea7a80bb8caee50bc7a3ddea?source=copy_link)), and I'm excited to recommend a $10k grant for this through Sunlight. This event is being organized by a credible team of OAI and A\ fellows, and has an interesting theory of change; understanding the amount of distillation going on in open-weights models seems broadly useful and good. I also think that hackathons (or, challenges/CTFs, which is flavored as) are great fieldbuilding initiatives, helping surface good talent, make them legible to others, and bringing people together.
It seems like this team already has $10-20k from https://r40.org/ and are waiting on Bluedot for another $20k. For a 30 person hackathon, this puts overall funding at about $1k/pp, which might seem a tad high at first for a hackathon, but much of that is allocated for compute costs (GPUs are pricey!), and seems reasonable for a more selected crowd.
We talked about whether it would be worth hosting at Mox instead of Constellation; Mox would have space for a much larger event (we had about ~200 for [this hackathon w/ METR](https://luma.com/xjcpo8tp)); but given the short time to the event, switching venues probably doesn't make sense here. (My biggest push would be for the team to expand the number of participants given more funding and relatively fixed overhead costs of organizing.)
I did ask that the organizing team to credit Manifund/Mox for the sponsorship (alongside other funders), eg with an announcement at the opening or closing. Overall, at Mox we're excited to host more AI safety hackathons & challenges, especially those that are scoped to an interesting subfield. For example, I personally think an "AI-powered grantmaking" challenge would be cool, since Caroline and I have been thinking a lot about this recently. Another recent hackathon I liked was https://swarmchasing.com/
I forgot to mention to Henry on the call, but I think getting into contact with the folks at https://chipsforhumanity.org/ might be interesting too, since they might have compute to gift. Might be out of scope for C4H, but maybe not!
Show more
[Henry Castillo](https://manifund.com/henryandrecastillo)
11 days ago
Thank you very much [@Austin](https://manifund.com/people/id/10bd8a14-4002-47ff-af4a-92b227423a74)! Another note on the high hackathon cost is that the compute-intensive challenge materials themselves would also be useful artifacts to release alongside the public report. It would provide a clean ground-truth evaluation set to support further development of these distillation-tracing methodologies. I did also fill out an application on the Chips for Humanity website. Excited to make this happen!
🔥2
Donations

* [Joachim Schaeffer (@R40)](https://manifund.com/joachimschaeffer40)
$10K
5d ago
* [Austin Chen](https://manifund.com/Austin)
via [Sunlight Fund](https://manifund.com/funds/sunlight)
$10K
11d ago

Similar
[Dhruv Sumathi](https://manifund.com/Dhruv712)
2
[AI For Humans Workshop and Hackathon at Edge Esmeralda](https://manifund.com/projects/ai-for-humans-workshop-and-hackathon-at-edge-esmeralda)
[Talks and a hackathon on AI safety, d/acc, and how to empower humans in a post-AGI world.](https://manifund.com/projects/ai-for-humans-workshop-and-hackathon-at-edge-esmeralda)
[Science & technology](https://manifund.com/causes/science)[Technical AI safety](https://manifund.com/causes/tais)[AI governance](https://manifund.com/causes/ai-gov)[Biosecurity](https://manifund.com/causes/biosec)[Global catastrophic risks](https://manifund.com/causes/gcr)
[0](https://manifund.com/projects/ai-for-humans-workshop-and-hackathon-at-edge-esmeralda#tabs)
$0 raised
🐝
[Sahil](https://manifund.com/Sahil)
155
[[AI Safety Workshop @ EA Hotel] Autostructures](https://manifund.com/projects/ai-safety-workshop--ea-hotel-autostructures)
[Scaling meaning without fixed structure (...dynamically generating it instead.)](https://manifund.com/projects/ai-safety-workshop--ea-hotel-autostructures)
[7](https://manifund.com/projects/ai-safety-workshop--ea-hotel-autostructures#tabs)
$8.55K raised
[Esben Kran Christensen](https://manifund.com/esbenkran)
136
[Run five international hackathons on AI safety research](https://manifund.com/projects/run-five-international-hackathons-on-ai-safety-research)
[Six-month support for a Program Manager to organize and execute international AI safety hackathons with Apart Research](https://manifund.com/projects/run-five-international-hackathons-on-ai-safety-research)
[Technical AI safety](https://manifund.com/causes/tais)[AI safety fieldbuilding](https://manifund.com/causes/ais-fieldbuilding)
[7](https://manifund.com/projects/run-five-international-hackathons-on-ai-safety-research#tabs)
$10.9K raised
🌸
[Liu Hao](https://manifund.com/liuhaoo314)
71
[How Far Do Instilled Values Generalise? Scaling Laws for SDF](https://manifund.com/projects/how-far-do-instilled-values-generalise-scaling-laws-for-sdf)

[Technical AI safety](https://manifund.com/causes/tais)
[1](https://manifund.com/projects/how-far-do-instilled-values-generalise-scaling-laws-for-sdf#tabs)
$10.3K raised
[Alex Cloud](https://manifund.com/kacloud)
72
[Compute for 4 MATS scholars to rapidly scale promising new method pre-ICLR](https://manifund.com/projects/compute-for-4-mats-scholars-to-rapidly-scale-promising-new-method-pre-iclr)

[Technical AI safety](https://manifund.com/causes/tais)
[5](https://manifund.com/projects/compute-for-4-mats-scholars-to-rapidly-scale-promising-new-method-pre-iclr#tabs)
$16K raised
[Furkan Elmas](https://manifund.com/Capter)
2
[Diamond Engine: Contextual Attention Perturbation for Intentional Hallucination](https://manifund.com/projects/diamond-engine-contextual-attention-perturbation-for-intentional-hallucination)
["Inducing context-driven chaos during inference to unlock non-linear token pathways, resolved through autonomous semantic homeostasis."](https://manifund.com/projects/diamond-engine-contextual-attention-perturbation-for-intentional-hallucination)
[Technical AI safety](https://manifund.com/causes/tais)[AI governance](https://manifund.com/causes/ai-gov)
[0](https://manifund.com/projects/diamond-engine-contextual-attention-perturbation-for-intentional-hallucination#tabs)
$0 raised
[Orpheus Lummis](https://manifund.com/orpheus)
28
[Horizon Events 2025](https://manifund.com/projects/horizon-events-2025)
[Non-profit facilitating progress in AI safety R&D through events](https://manifund.com/projects/horizon-events-2025)
[Technical AI safety](https://manifund.com/causes/tais)[Global catastrophic risks](https://manifund.com/causes/gcr)
[6](https://manifund.com/projects/horizon-events-2025#tabs)
$0 raised
[Anthony Ozerov](https://manifund.com/ozerov)
2
[Evaluating the safety, ethics, and values of quantized and finetuned open models](https://manifund.com/projects/evaluating-the-safety-ethics-and-values-of-quantized-and-finetuned-open-models)
[Help me evaluate the safety, ethics, and values of the quantized and fine-tuned open-weight LLMs that individuals and enterprises are actually using.](https://manifund.com/projects/evaluating-the-safety-ethics-and-values-of-quantized-and-finetuned-open-models)
[Technical AI safety](https://manifund.com/causes/tais)[Global catastrophic risks](https://manifund.com/causes/gcr)
[0](https://manifund.com/projects/evaluating-the-safety-ethics-and-values-of-quantized-and-finetuned-open-models#tabs)
$0 raised
