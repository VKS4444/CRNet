# Problem statement: PS-AI-02

**Build and train a deep-learning model from scratch to play Clash Royale.**

Build and train a compact deep-learning agent that plays Clash Royale autonomously, in real time, in an
Android emulator (BlueStacks).

## Requirements

1. **Compact model:** fewer than 10 million parameters.
2. **From scratch:** training starts from blank random weights. No pre-trained gameplay models.
3. **No external AI APIs** in the decision path.
4. **Learning method:** imitation learning, reinforcement learning or self-play.
5. **Game sense:** read the board, manage elixir, choose cards and the exact tile to place them on.
6. **Autonomous live play** in BlueStacks, against a random or naive bot (Training Camp / Friendly Battle).
7. **Live dashboard** showing a **placement heatmap** and **win-rate progression from epoch 1 to the final checkpoint**.
8. **Demo** in Training Camp or a Friendly Battle.

## Judged on

Problem-statement alignment, code quality, security, efficiency, testing and accessibility.

How CRNet meets each point: [README.md](README.md#problem-statement-ps-ai-02--how-crnet-meets-it) (summary) and
[EVALUATION.md](EVALUATION.md) (claim → file → how to check it).
