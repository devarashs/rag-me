# Frequently asked questions

## What is Arash's main tech stack?

Arash's main stack is Node.js and TypeScript with NestJS, PostgreSQL and Redis, on AWS and Cloudflare. He also writes Go for networking tools and Python at a working level.

## How many years of experience does Arash have?

Arash has about six years of professional experience, starting as a freelance full-stack developer in 2020. He was Lead Backend Engineer at Hypersonic Laboratories until September 2026, and since November 2026 he has been IT Systems & Automations Coordinator at Dragonfruit.

## Has Arash worked with payments?

Yes. At Hypersonic Laboratories Arash built an idempotent Stripe economy service where duplicate webhooks could never double-charge, plus a creator marketplace with server-signed orders, escrow and payout maturation. He also handled cryptocurrency payments in automated billing during his independent network infrastructure work.

## Has Arash built AI or LLM products?

Yes. Arash built Dreamer at Hypersonic Laboratories, an AI world-building product with a per-user Cloudflare Sandbox, an MCP server, LLM routing through OpenRouter, 3D asset generation through Meshy, and usage-based billing tied to model cost. He also worked on Hypersonic's unreleased internal multi-agent harness, where he built real-time voice chat on Alibaba Cloud Qwen.

## Has Arash worked with real-time voice AI?

Yes. At Hypersonic Laboratories Arash built real-time voice chat for the studio's unreleased internal multi-agent harness on Alibaba Cloud's Qwen realtime model. The model was only called through the API; Arash built everything around it, including voice activity detection (VAD), turn management and barge-in, noise suppression, and audio buffering and streaming. He also added voice messages (speech-to-text) and read-aloud replies (text-to-speech) to the harness's text agents.

## Has Arash built agent memory or context management?

Yes. At Hypersonic Laboratories Arash built memory and context management for the AI agents in the studio's multi-agent harness, both text and voice: conversation history, summarisation of long sessions, and provider-side prompt caching to reduce latency and cost.

## Has Arash used Microsoft Azure?

Lightly. At Hypersonic Laboratories Arash used Azure to obtain the code-signing certificate for the studio's Electron launcher, and a few of the Helix game servers ran on Azure, though most were provisioned through OVH Public Cloud. His main cloud experience is AWS, Cloudflare and OVH.

## Has Arash built MCP servers?

Yes. At Dragonfruit, his current job, Arash built a custom MCP server from scratch that connects the team's tools to their AI workflows. At Hypersonic Laboratories he built the MCP server in Dreamer, which gives each user's agent narrow, hand-reviewed tool contracts.

## Does Arash know Go?

Yes. Arash wrote sluice, an open-source Go tool for multiplexed TLS-pinned TCP tunnels with Prometheus metrics; netforge, a zero-dependency network and security toolkit with hand-built raw packets, X.509 and AES-GCM tooling, and automated semantic-version releases; autossh-proxy, which keeps SSH proxies running and fails over between servers; and DirectPortForward-Go, a high-performance TCP port forwarder. He built high-concurrency network infrastructure tooling in Go that handled thousands of simultaneous connections.

## Does Arash have Python experience?

Yes, at a working level. market-lens, Arash's real-time crypto market data tool, is built with Python asyncio. His machine learning and research projects are also in Python: EC-h-Louvain (his research on hypergraph community detection), a Reinforcement Learning Playground with Stable-Baselines3, and a PyTorch facial attribute classifier.

## Does Arash have machine learning experience?

Yes. Arash has trained models himself, not only called LLM APIs. He built a PyTorch facial attribute classifier combining ResNet-18, a bidirectional LSTM and multi-head attention; trained PPO, DQN and SAC reinforcement learning agents across six Gymnasium environments with Stable-Baselines3; and, in his EC-h-Louvain research project, tested graph embeddings and k-means clusters as starting points for the Louvain and h-Louvain algorithms in hypergraph community detection, and found that they mostly do not help.

## Has Arash built mobile apps?

Yes. Arash built Cubby Drive Client, an open-source Android-first SSH/SFTP file manager in React Native and TypeScript with a custom native module he wrote in Kotlin. As a freelancer, he was the React Native developer of the Android app for Melk Pro, which he also published. Melk Pro is a real-estate listings business.

## What's the most impressive thing Arash has built?

The FastCDC delta-patching system for Hypersonic's game launcher. It brought a 70 GiB Unreal editor update down to about 70 MB, where the comparable Steam update was around 50 GiB, and Arash verified the chunking byte-for-byte against a reference implementation.

## Does Arash know GraphQL?

Arash has used GraphQL in small personal projects but not in production; his production APIs have been REST and RPC. He is confident he could pick it up for a production API, since it builds on the same backend fundamentals he works with daily.

## Has Arash led a team?

Yes, in a hands-on lead role. As Lead Backend Engineer at Hypersonic Laboratories, Arash started as one of two backend engineers and then became the sole backend engineer, owning the whole backend. He also guided two frontend engineers, helping them and distributing frontend tasks between them.

## Why did Arash leave Hypersonic Laboratories?

Arash was laid off. Hypersonic Laboratories went through several rounds of layoffs that took the engineering team from more than 25 engineers down to three. Arash was one of the last three, and was let go in the final round in September 2026.

## Does Arash work in Agile or Scrum teams?

Yes. At Hypersonic Laboratories Arash worked in sprints: sprint planning, breaking projects into milestones with estimates, and reporting progress to the studio's leadership. He also reviewed the code of the two frontend engineers he guided.

## Does Arash write tests?

Yes. When Arash joined Hypersonic Laboratories there was no testing pipeline and other teams faced daily backend regressions. He built an automated test pipeline that ran before every deploy, split the platform into dev, staging and production environments, and added more than 2,500 tests from unit to end-to-end across Hypersonic's projects, which ended the daily regressions. With more than 70% of the backend covered, uptime reached 100% in most weeks according to Better Stack, up from weeks as low as 88% before.

## Are there gaps in Arash's career?

A few short ones, and they have clear reasons. For most of his professional career Arash was also studying, so at times he took time off work to focus on his studies, and at other times he was between jobs. From October 2023 to June 2024 he also spent a lot of time on ChillHubCore, his personal project: e-Vision, a service for creating online shops with built-in CMS and CRM. It ran alongside the early months of his independent network infrastructure work, and he stopped developing it as that work took over, later making it public and archiving it.

## When can Arash start?

Arash is currently working at Dragonfruit and is open to new opportunities. For a start date, ask him directly at me@devarash.icu.

## Does Arash use AI coding tools?

Yes, daily, with Claude Code and his own skill files. Arash reviews by hand anything touching money, authentication or user data.

## Where is Arash based?

Arash is based in Yerevan, Armenia (UTC+4). He can work remotely as a contractor, or through an employer of record, for a company based anywhere, as he did for UK-based Hypersonic Laboratories. He is also open to relocation worldwide, with the UAE and EU among his preferred destinations.

## Is Arash open to relocation?

Yes. Arash is open to relocating worldwide, with the UAE and EU countries among his preferred destinations. Relocating to the US, UK, EU or Canada would require visa sponsorship. Working remotely does not: Arash can work as a contractor for a company located anywhere, as he did in his previous role with UK-based Hypersonic Laboratories.

## Does Arash need visa sponsorship?

Only to relocate. Arash can work remotely as a contractor, or through an employer of record, for a company located anywhere, with no sponsorship needed; his previous role, at UK-based Hypersonic Laboratories, was a contractor arrangement. To relocate to the US, UK, EU or Canada, he would need visa sponsorship.

## Has Arash administered team tools like Jira, Linear or Google Workspace?

Yes. At Hypersonic Laboratories Arash administered the studio's Linear (the main tracker, used heavily), Jira, Trello and Perforce, managing projects, workflows, members and access. He has also administered Google Workspace, Notion and a team password manager, at Hypersonic, in his independent network infrastructure work, as a freelancer and in his own projects. He has used ClickUp as a regular user, not as an administrator.

## Does Arash have IT operations or automation experience (Make, Zapier)?

Yes, it is part of his current job. At Dragonfruit, Arash builds and maintains automations in Google Apps Script and Make for a company of 80+ people, manages role-based access to its tools, and has run technical audits to find dormant accounts, reduce costs, and set billing caps that prevent surprise charges. Before that, alongside his engineering work at Hypersonic Laboratories, Arash handled account onboarding and offboarding, permissions and access levels, login and access troubleshooting, and access audits; there and in his independent network infrastructure work he also configured integrations, managed software licenses, tracked software spending and wrote technical documentation. At Hypersonic he also built a small multi-step Make automation that notified the team about meetings. His automation-platform experience is with Make rather than Zapier. Heavier automation he builds directly against APIs and webhooks, such as the Telegram bots that automated billing in his network infrastructure work.

## How can I contact Arash?

Email Arash at me@devarash.icu, or see https://devarash.icu and https://www.linkedin.com/in/arashsalehkhah/.
