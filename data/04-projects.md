# Projects

## sluice (Go, open source)

sluice is Arash's open-source TCP tunnelling tool written in Go, a single binary with three modes: a plain port forwarder, an encrypted TLS hop between two hosts, and reverse tunnels that expose services behind NAT through a public host. The TLS hop and the reverse tunnels use certificate pinning, and a reverse tunnel multiplexes many connections over one TLS session. Every mode has configurable connection limits, a graceful drain on shutdown, and Prometheus metrics for connections, bytes relayed and failures. New connections can also be rate limited per client address.

The current release is v0.1.1 (December 2026); the project still calls itself pre-release. It added PROXY protocol v2, so the plain forwarder and the receiving end of the TLS hop can tell a backend the address of the client that connected to them. On a reverse tunnel server, the connection cap and the per-client rate limit now cover the whole server, across all public ports, instead of each port separately. sluice shows Arash's work on networking, concurrency in Go, and observability.

Repository: https://github.com/devarashs/sluice

## netforge (Go, open source)

netforge is Arash's open-source network and security toolkit: a single Go binary with zero third-party dependencies, built entirely on the Go standard library. It has five tool groups: `stress` for authorized load and resilience testing of infrastructure you own (HTTP, TCP, UDP, ICMP and raw SYN), `cert` for generating and inspecting X.509 certificates (self-signed CAs and leaf certificates with RSA, ECDSA or Ed25519 keys), `tls` for inspecting the TLS that your own servers present, `crypto` for hashing, secure random, AES-256-GCM passphrase encryption and RSA-OAEP, and `net` for read-only diagnostics such as port scanning, latency checks, uptime monitoring and DNS lookups.

The `tls` commands arrived in v0.3.0 (December 2026). `tls connect` shows a server's TLS version, cipher suite and certificate chain, and whether the certificate verifies. `tls expiry` lists the days left on the certificates of several servers and exits with an error code when one is close to expiring, so it can run from cron.

Arash built netforge to understand network tooling at a low level rather than through a library. He assembled IPv4 and TCP headers byte by byte with their one's-complement checksums and sent raw SYN segments through a raw socket, implemented PBKDF2 key derivation on top of HMAC himself, and wrote a small command-tree CLI framework. The load-testing commands refuse to run without an explicit authorization flag and never spoof source addresses.

netforge's releases are fully automated: every push to main runs CI on Linux, macOS and Windows (gofmt, go vet, race-enabled tests, build). A separate release workflow repeats go vet and the tests, computes the next semantic version from Conventional Commit messages, and publishes cross-compiled binaries for Linux and macOS (amd64 and arm64) and Windows (amd64), with checksums.

Repository: https://github.com/devarashs/netforge

## autossh-proxy (Go and Bash, open source)

autossh-proxy is Arash's open-source tool for keeping SSH SOCKS5 proxies running through your own server. It began as an interactive Bash script (`start.sh`) that manages `autossh`. It now also has a Go version, a single program with no dependencies outside the standard library that runs the system's own `ssh`. The Go version is ready to try and is meant to replace the script; it supports Linux.

In the Go version, one supervisor process per tunnel starts `ssh`, checks that the proxy really answers, and restarts it with increasing delays. A profile can list several servers: when one fails, the next takes over on the same local address. An optional check page detects a server that is connected but has no internet access. After a server's key changes, only servers whose keys are already recorded can take over. It also has JSON output and exit codes for scripts, a systemd user unit, and an import of the script's profiles. Its tests include end-to-end runs against real `sshd` servers. autossh-proxy shows Arash's work on process supervision, failover and SSH.

Repository: https://github.com/devarashs/autossh-proxy

## DirectPortForward-Go (Go, open source)

DirectPortForward-Go is Arash's open-source, high-performance TCP port forwarder written in Go. It handles thousands of concurrent connections and has metrics, connection limiting, graceful shutdown and configurable timeouts. An encrypted variant of DirectPortForward-Go adds tunnel-level encryption. Cross-platform binaries are built with GitHub Actions.

Repository: https://github.com/devarashs/DirectPortForward-Go

## market-lens (Python and React, open source)

market-lens is Arash's open-source real-time crypto market microstructure tool. It ingests live order books and trades from 9 crypto exchanges, plus forced liquidations where the exchange publishes them, using Python asyncio. It normalises the different exchange formats and contract units into one consistent model, records the history in SQLite, and shows the results in a React and TypeScript front end. Each feed has its own adapter that reconnects by itself, so one failing exchange does not take down the others. market-lens shows Arash's work on real-time data pipelines, unreliable third-party APIs, and Python.

Repository: https://github.com/devarashs/market-lens

## crypto-dono (TypeScript, open source)

crypto-dono is Arash's open-source, self-hosted service for crypto donations on live streams. A viewer donates on the streamer's own page and pays through NOWPayments' hosted checkout, and the donation appears as an alert in OBS, optionally read aloud with the Piper text-to-speech engine. It also shows Twitch and Kick events such as follows and subscriptions in the same overlay, and has a paid soundboard, a donor leaderboard, message filtering and an admin page. It is built for one streamer per installation.

Every payment webhook's HMAC-SHA512 signature is verified before it is trusted, and a payment is recorded only once however often the webhook is retried. A payments ledger keeps one row per payment, so a donation counts for the amount actually received: several payments for one donation are added up, and refunded ones are left out again. The service also asks NOWPayments about unfinished payments, which recovers most missed webhooks.

Alerts reach OBS over Server-Sent Events. Alerts that no overlay has shown yet wait in the database, so they survive a closed OBS and a restart of the service, for up to a day for donations and an hour for platform events by default. The streamer can also show a donation goal as an overlay with a progress bar, and export the whole donation history as a CSV file.

crypto-dono is built with TypeScript on Node.js 24, Fastify, Zod and SQLite, ships as a Docker image with Docker Compose, and has a Vitest suite that runs in CI.

Repository: https://github.com/devarashs/crypto-dono

## Cubby Server (TypeScript, open source)

Cubby Server is an open-source, self-hosted, privacy-first cloud storage server that Arash built under ZeroNode Labs. It is designed to run on a cheap VPS next to other self-hosted apps and store files in any S3-compatible backend, such as AWS S3, Cloudflare R2 or MinIO. Cubby Server provides a REST API for user authentication (JWT) and file and folder management, uploads and downloads, and ships with Docker Compose plus interactive setup scripts for Windows and Linux that generate secure credentials and initialise the database. It is built with TypeScript, Fastify, PostgreSQL, Prisma and Docker. Cubby Server is in active development; end-to-end encryption is the main goal on its roadmap.

Repository: https://github.com/ZeroNode-Labs/cubby-server

## Cubby Drive Client (React Native and Kotlin, open source)

Cubby Drive Client is an open-source, Android-first mobile file manager for Linux servers over SSH/SFTP, which Arash built under ZeroNode Labs. It lets users browse, upload, download and edit files on a remote server and stream media directly from it. Features include saved connection profiles with password or SSH key authentication, credentials stored in the platform keychain, queue-based transfers with retry, pause/resume and checkpointed downloads, automatic reconnection when a session drops mid-transfer, and a remote text editor.

Cubby Drive Client is built with React Native (bare workflow) and TypeScript, using Zustand for state, on top of a native Android module Arash wrote in Kotlin with the SSHJ library. Media playback works through a local HTTP range-request proxy in native code, and host keys use a trust-on-first-use model.

Repository: https://github.com/ZeroNode-Labs/cubby-drive-client

## EC-h-Louvain: hypergraph community detection (Python, research)

EC-h-Louvain is Arash's open-source research project on community detection in hypergraphs. It embeds the hypergraph into a vector space (with Node2Vec, DeepWalk and hyper2vec), clusters the embeddings with k-means, and uses those clusters as the starting communities for two algorithms: Louvain on a graph built from the hypergraph, and h-Louvain, which works on the hypergraph directly. Starting h-Louvain from the clusters is the idea behind the project's name. Arash's repository has its own h-Louvain for this, written from the published paper.

The idea was tested on three datasets, with 30 runs per variant and a plan written before the runs. The result is mostly negative: starting from embedding clusters usually gives lower modularity than starting from single nodes. With more starting clusters it helps h-Louvain on one of the three datasets, but a later check found that a much cheaper start does about as well there. It is a personal project, not published research.

Repository: https://github.com/devarashs/EC-h-Louvain

## Reinforcement Learning Playground (Python, open source)

The Reinforcement Learning Playground is Arash's open-source collection of reinforcement learning experiments built with Stable-Baselines3, Gymnasium and PyTorch. Arash trained agents on six environments, choosing the algorithm to fit each one: PPO for CartPole and the grid-based MiniHack Room, DQN for MountainCar, Acrobot and LunarLander, and SAC for the continuous-action MountainCarContinuous. He wrote custom environment wrappers, including reward shaping that makes the sparse-reward MountainCarContinuous task learnable, and wall-penalty and goal-reward wrappers for MiniHack. Training uses separate evaluation environments, automatic best-model checkpointing and TensorBoard monitoring, and each environment has a written work report.

Repository: https://github.com/devarashs/implementation-for-stable-baselines3-gym

## Facial attribute classification (Python, open source)

Arash's facial attribute classification project is a PyTorch deep learning model for predicting the "Male" attribute on the CelebA face dataset. It uses a hybrid architecture: a pretrained ResNet-18 extracts spatial features (transfer learning from ImageNet), a bidirectional LSTM models the relationships between those features as a sequence, and a multi-head attention layer weights the most relevant image regions. The data pipeline uses the Hugging Face `datasets` library with stratified train and validation splits. The training script is deliberately sized for limited hardware such as Google Colab, so the project's value is the architecture and implementation rather than headline accuracy.

Repository: https://github.com/devarashs/facial_attribute_classification

## e-Vision e-commerce platform (Node.js, React, Next.js, MongoDB; 2024, archived)

e-Vision is an e-commerce platform Arash built end to end as ChillHubCore, his personal project, mostly in 2024. The goal was a service that let users create their own online shops, with built-in CMS and CRM. Arash started it in October 2023 with a Node.js server template and built e-Vision itself from February to June 2024, alongside the early months of his independent network infrastructure work. As that work took over he stopped developing e-Vision, and later made it public and archived it. It has four parts, all written by Arash: an Express and MongoDB server, a React admin panel, a Next.js page builder, and a documentation repository.

The e-Vision server covers users, products, orders, promotions, transactions, tickets, blogs and CMS pages, with Zod input validation, JWT authentication, API-key middleware, rate limiting, image uploads to S3 and Cloudinary with sharp processing, a Telegram bot integration, and Jest tests. Payment approval runs inside a MongoDB multi-document transaction, so an order and its product stock are updated together or not at all. A separate Socket.IO server handles real-time features. The server grew out of Arash's own Node.js, Express and MongoDB server template (NEM-Server-Template).

The e-Vision admin panel is a React app (Mantine, Redux Toolkit, React Query, TipTap rich-text editing) for running the store: products, orders, promotions, CMS content, customer tickets and role-based permissions. The e-Vision page builder is a Next.js app with Tailwind CSS, Radix UI and shadcn-style components.

Repositories: https://github.com/ChillHubCore/e-Vision-Server, https://github.com/ChillHubCore/e-Vision-admin-panel, https://github.com/ChillHubCore/e-vision-page-builder

## Nodeeweb Framework (Node.js, React, MongoDB)

Nodeeweb is a no-code/low-code MERN framework for rapid app development, made by the company Idehweb. Arash was part of the Idehweb team that built Nodeeweb, working as a freelancer, and worked on its visual drag-and-drop page builder and its CMS and CRM modules. The Nodeeweb framework powers more than 6 production websites, including Gameboss (https://gameboss.shop), Titipluse (https://titipluse.com) and Gomrok24 (https://gomrok24.com).

Websites: https://nodeeweb.com, https://idehweb.com

## Helix Game Platform (Hypersonic Laboratories)

Helix is the production gaming platform whose backend Arash led at Hypersonic Laboratories. The Helix backend includes a REST API, an economy microservice over RPC with real-money Stripe transactions, the Dreamer AI world-building feature, the package registry's dependency model, the Electron launcher with content-addressed delta updates, and the CI/CD and watchdog systems underneath it. Stack: NestJS, Stripe, microservices, Railway and Cloudflare.

Website: https://helixgame.com
