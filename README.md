<h1 align="center">Rasa Open Source</h1>

<div align="center">

[![Build agents with the Rasa platform](https://img.shields.io/badge/Rasa_platform-Start_here-181210)](https://rasa.com/platform?utm_source=github&utm_medium=readme&utm_campaign=rasa-oss)
[![Get a free Developer Edition license](https://img.shields.io/badge/Developer_Edition-Free_license-F2C6C2)](https://rasa.community/license/?utm_source=github&utm_medium=readme&utm_campaign=rasa-oss)
[![Join our Discord](https://img.shields.io/badge/Discord-Join_us-5865F2?logo=discord&logoColor=white)](https://rasa.community/join/?utm_source=github&utm_medium=readme&utm_campaign=rasa-oss)
[![r/rasa_agents on Reddit](https://img.shields.io/badge/Reddit-r%2Frasa__agents-FF4500?logo=reddit&logoColor=white)](https://www.reddit.com/r/rasa_agents/)
[![Follow Rasa on LinkedIn](https://img.shields.io/badge/LinkedIn-Follow_Rasa-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/company/rasa./)
[![PyPI version](https://badge.fury.io/py/rasa.svg)](https://badge.fury.io/py/rasa)
[![Supported Python Versions](https://img.shields.io/pypi/pyversions/rasa.svg)](https://pypi.python.org/pypi/rasa)
[![Build Status](https://github.com/RasaHQ/rasa/workflows/Continuous%20Integration/badge.svg)](https://github.com/RasaHQ/rasa/actions)
[![Documentation Status](https://img.shields.io/badge/docs-stable-brightgreen.svg)](https://rasa.com/docs)

</div>

<br />

<div align="center">
  <h3>🚧 <b>Note: Maintenance Mode</b> 🚧</h3>
  <p>
    Rasa Open Source is in maintenance mode: it gets security and compatibility fixes, but no new features.
    <br />
    For new projects, build conversational AI agents with the <b><a href="https://rasa.com/platform?utm_source=github&utm_medium=readme&utm_campaign=rasa-oss">Rasa platform</a></b>. The Developer Edition is free.
  </p>
</div>

<hr />

## 🚀 Building something new? Use the Rasa platform

The Rasa platform is where teams build, test and run conversational AI agents for chat and voice, on infrastructure they choose.

* **Skills in plain language:** describe what your agent should do. The orchestrator picks the right skill, calls your tools and keeps track of the conversation.
* **Control where it counts:** require information, confirm an action, enforce a sequence or fix an exact response wherever your business needs it.
* **Voice and chat:** You can run voice and chat separately, or combined. Reuse and adapt the same skills across channels.
* **Built for the whole AI Product team:** engineers work in code and in their IDE of choice, while product, design and QA build new user journeys, review conversations, run simulations and evaluations in Rasa Studio, the low-code UI. Agents are versioned in git like the rest of your code.

👉 **[Get a free Developer Edition license](https://rasa.community/license/?utm_source=github&utm_medium=readme&utm_campaign=rasa-oss)** and **[follow the quickstart](https://rasa.community/quickstart/?utm_source=github&utm_medium=readme&utm_campaign=rasa-oss)**.

---

## 🧠 Come hang out with other agent builders

Got a weird edge case, a cool build, or a hot take on agent architecture? Bring it.

| | Where | Go there for |
|---|---|---|
| 💬 | **[Discord](https://rasa.community/join/?utm_source=github&utm_medium=readme&utm_campaign=rasa-oss)** | Live help, office hours with the Rasa team, and builders swapping notes in real time |
| 🧵 | **[r/rasa_agents](https://www.reddit.com/r/rasa_agents/)** | Questions, show-and-tell, and threads you can search later |
| 💼 | **[LinkedIn](https://www.linkedin.com/company/rasa./)** | Launches, events, and what's next for the platform |

📚 You can also check out tutorials in the [Library](https://rasa.community/library/?utm_source=github&utm_medium=readme&utm_campaign=rasa-oss) and see what people are shipping in the [Showcase](https://rasa.community/showcase/?utm_source=github&utm_medium=readme&utm_campaign=rasa-oss).

---

<br>
<br>

# Rasa Open Source (Legacy)

> **Note:** The documentation and installation instructions below apply to the the legacy Rasa Open Source framework. For the latest experience, [read the docs](https://rasa.com/docs).

Rasa is an open source machine learning framework for automating text and voice-based conversations. With Rasa, you can build contextual assistants on:

- Facebook Messenger
- Slack
- Google Hangouts
- Webex Teams
- Microsoft Bot Framework
- Rocket.Chat
- Mattermost
- Telegram
- Twilio
- Your own custom conversational channels

Rasa helps you build contextual assistants that can handle layered conversations with lots of back-and-forth. 

### 📚 Resources
- 🤓 [Read the docs](https://rasa.com/docs/rasa/)
- 😁 [Install Rasa](https://rasa.com/docs/rasa/installation/environment-set-up)
- 🚀 [Learn all about Conversational AI](https://learning.rasa.com/)
- 🏢 [Explore the enterprise platform](https://rasa.com/product/rasa-platform/)

## Development Internals & Contributing

We are happy to receive contributions. Please review our [Contribution Guidelines](CONTRIBUTING.md) before getting started.

### Installation for Development
Rasa uses **Poetry** for packaging and dependency management.

1.  **Install Poetry**: Follow the [official guide](https://python-poetry.org/docs/#installation).
2.  **Build from source**:
    ```bash
    make install
    ```
    *Note for macOS users*: If you run into compiler issues, try `export SYSTEM_VERSION_COMPAT=1` before installation.

### Running Tests
Make sure you have development requirements installed:

```bash
make prepare-tests-ubuntu # Ubuntu/Debian
make prepare-tests-macos  # macOS
make test                 # Run tests
```

### Releases

Rasa follows Semantic Versioning.

  * **Major**: Incompatible API changes
  * **Minor**: Backward-compatible functionality
  * **Patch**: Backward-compatible bug fixes

For full details on our release cadence and maintenance policy, visit our [Product Release and Maintenance Policy](https://rasa.com/rasa-product-release-and-maintenance-policy/).

## License

Licensed under the Apache License, Version 2.0. Copyright 2022 Rasa Technologies GmbH. [Copy of the license](https://www.google.com/search?q=LICENSE.txt).
