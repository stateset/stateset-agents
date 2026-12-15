StateSet Agents Documentation
=============================

Welcome to the official documentation for **StateSet Agents**, a comprehensive framework for training multi-turn AI agents using reinforcement learning techniques.

🚀 **What is StateSet Agents?**

StateSet Agents is a production-ready framework that enables you to:

- 🤖 **Create and train AI agents** using state-of-the-art reinforcement learning
- 💬 **Build conversational AI** with multi-turn dialogue capabilities
- 🎯 **Implement custom reward functions** for domain-specific training
- 📊 **Monitor and analyze** agent performance in real-time
- 🔒 **Deploy securely** with built-in authentication and authorization
- ☁️ **Scale horizontally** with distributed training support

📖 **Quick Start**

.. code-block:: python

   import asyncio

   from stateset_agents import ConversationEnvironment, MultiTurnAgent, train
   from stateset_agents.core.agent import AgentConfig

   async def main() -> None:
       config = AgentConfig(
           model_name="stub://quickstart",
           use_stub_model=True,
           system_prompt="You are a helpful AI assistant.",
       )
       agent = MultiTurnAgent(config)
       await agent.initialize()

       environment = ConversationEnvironment(
           scenarios=[
               {
                   "id": "welcome",
                   "topic": "general_help",
                   "user_responses": [
                       "Hi there, can you help me learn Python?",
                       "What should I build first?",
                   ],
               }
           ]
       )

       await train(
           agent=agent,
           environment=environment,
           num_episodes=4,
           training_mode="single_turn",
       )

   if __name__ == "__main__":
       asyncio.run(main())

Run the maintained smoke-tested example with ``python examples/quick_start.py``.

📚 **Contents**

.. toctree::
   :maxdepth: 2
   :caption: Getting Started

   installation
   quickstart
   open_weight_rl
   whitepaper_yellowpaper
   controlled_rl_stack
   weight_studio
   river_provider
   platform_tour
   cookbook
   qwen3_5_starter
   kimi_k2_6_starter
   kimi_k3_starter
   muse_glimmer_starter
   frontier_finetuning
   muse_spark_open
   nemotron_3_5_starter
   nemotron_3_5_vl
   qwen3_8_starter
   qwen3_coder_starter
   gpt_oss_starter
   deepseek_v4_starter
   inkling2_mini_starter
   glm5_1_starter
   glm5_2_starter
   examples

.. toctree::
   :maxdepth: 2
   :caption: User Guide

   core-concepts
   agents
   environments
   rewards
   training
   monitoring
   security

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api/agent
   api/environment
   api/reward
   api/training
   api/monitoring
   api/security
   api/enhanced-api

.. toctree::
   :maxdepth: 2
   :caption: Advanced Topics

   distributed-training
   custom-rewards
   performance-optimization
   deployment
   troubleshooting

.. toctree::
   :maxdepth: 2
   :caption: Development

   contributing
   architecture
   testing
   changelog
   license

🔗 **Links**

- 📦 `PyPI <https://pypi.org/project/stateset-agents/>`_
- 📚 `GitHub <https://github.com/stateset/stateset-agents>`_
- 🐛 `Issue Tracker <https://github.com/stateset/stateset-agents/issues>`_
- 💬 `Discussions <https://github.com/stateset/stateset-agents/discussions>`_
- 📧 `Security <SECURITY.md>`_

📞 **Support**

If you need help or have questions:

- 📖 Check the :doc:`troubleshooting` guide
- 💬 Join our `Discord community <https://discord.gg/stateset>`_
- 🐛 `Open an issue <https://github.com/stateset/stateset-agents/issues>`_
- 📧 Contact: team@stateset.ai

🤝 **Contributing**

We welcome contributions! See our :doc:`contributing` guide for details on:

- Setting up a development environment
- Coding standards and guidelines
- Submitting pull requests
- Reporting bugs and requesting features

📄 **License**

This project is licensed under the Business Source License 1.1 - see the :doc:`license` file for details.

**© 2024 StateSet. All rights reserved.**
