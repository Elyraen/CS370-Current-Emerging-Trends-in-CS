# Treasure Hunt Game: Deep Q-Learning Pirate Agent
 
A reinforcement learning project in which a pirate agent learns to navigate an 8x8 maze and reach the treasure using **deep Q-learning**. The agent isn't given a path. It learns one through trial, error, and experience replay.
 
## Project Overview
 
The theme is a treasure hunt game where the player must find the treasure before the pirate does. I didn't build the whole game. My job was to implement the **intelligent agent**, the pirate, which uses a neural network to estimate the value (Q-value) of each possible move and learn the best route from any starting cell to the treasure in the bottom-right corner.
 
The pirate can move in four directions: left, up, right, and down.
 
## Code Provided vs. Code I Wrote
 
### Provided in the starter code
 
- `TreasureMaze.py`: the maze environment, including `reset`, `observe`, `act`, and `valid_actions`
- `GameExperience.py`: the experience replay memory, with `remember`, `predict`, and `get_data`
- The 8x8 maze matrix, the `show()` visualization helper, and the action constants
- Exploration hyperparameters (`epsilon`, `epsilon_min`, `epsilon_decay`)
- `build_model()`: a neural network with two hidden `Dense` layers using PReLU activations, a 4-value output layer, the Adam optimizer, and MSE loss
- `train_step()`, `play_game()`, `completion_check()`, and `format_time()`
 
### Written by me
 
I implemented the core of the `qtrain()` function (the section after `#START_HERE`):
 
- **Episode setup:** each epoch starts the pirate at a random free cell, resets the maze, and observes the initial state.
- **Epsilon-greedy action selection:** with probability `epsilon` the pirate explores with a random valid action. Otherwise it exploits by choosing the action with the highest predicted Q-value.
- **Acting and recording:** the agent calls `qmaze.act()` to get the next state, reward, and game status. Wins and losses are tracked in `win_history`, and each transition `[previous_envstate, action, reward, env_state, game_over]` is stored in replay memory.
- **Learning from replay:** after every step, a batch is pulled with `experience.get_data()` and passed to `train_step()`. The average loss is tracked per epoch.
- **Target network updates:** the target network is periodically synced with the main model to stabilize training.
- **Exploration schedule and stopping condition:** epsilon decays as the win rate improves. Training stops only when the win rate reaches the threshold **and** `completion_check()` confirms the pirate can solve the maze from every free starting cell.
 
## How the Algorithm Works
 
1. Pick a random free starting cell and reset the maze.
2. Choose an action: explore (random) with probability `epsilon`, otherwise exploit (best Q-value).
3. Take the action, then observe the reward, new state, and game status.
4. Store the experience in replay memory.
5. Sample a batch from memory and train the network to reduce the gap between predicted and target Q-values.
6. Repeat until the game ends, then repeat across epochs while exploration gradually decreases.
7. Validate with `completion_check()` before stopping.
 
## Training Configuration
 
```python
model = build_model(maze)
qtrain(
    model,
    maze,
    n_epoch=1000,
    max_memory=8 * maze.size,
    data_size=32,
    target_update_freq=50
)
```
 
| Hyperparameter | Value |
| --- | --- |
| Max epochs | 1000 |
| Replay memory size | `8 * maze.size` |
| Batch size (`data_size`) | 32 |
| Target network update frequency | every 50 epochs |
| Initial epsilon | 1.0 |
| Minimum epsilon | 0.05 |
| Epsilon decay | 0.995 |
 
## Results
 
Training reached a **100% win rate and passed the completion check at epoch 349**, in about **8 minutes 41 seconds**. The pirate successfully navigated from the top-left corner to the treasure in the bottom-right.
 
- **Early training:** the win rate stayed near 0 to 0.5 while exploration was high.
- **Mid training:** the win rate climbed into the 0.9s around epochs 213 to 222.
- **Late training:** the win rate held steady at 1.0 from about epoch 257 onward, while the loss dropped.
 
> **Key lesson:** a 100% win rate over recent games isn't proof of success. The pirate could have gotten lucky on easy starting cells. `completion_check()`, which tests every free starting position, is what actually validates the solution.
 
## Reflection
 
### What do computer scientists do, and why does it matter?
 
Computer scientists solve problems by designing, building, and evaluating computational systems, from algorithms to the infrastructure and intelligent systems people rely on. This project is a small version of that. Instead of hard-coding a path through the maze, I built a system that learns one from experience. That same idea of learning from feedback powers robotics, recommendation systems, logistics optimization, and game-playing agents. It matters because these tools extend what people can do by automating complex decisions and finding solutions that would be impractical to program by hand.
 
### How do I approach a problem as a computer scientist?
 
1. **Understand the problem and the provided system first.** I read the existing classes and pseudocode before writing anything so my code would fit the environment's design.
2. **Break the problem into smaller parts.** Action selection, experience storage, training, and evaluation each became a manageable piece.
3. **Build, test, and measure.** I used the loss, win rate, and completion check as concrete evidence rather than relying on a hunch.
4. **Iterate with hyperparameters.** Epsilon decay, replay memory size, batch size, and target update frequency all affect how fast and how reliably the agent learns, so tuning them is part of the engineering.
5. **Validate rigorously.** I tested against every starting position, not just a single run.
 
### What are my ethical responsibilities to the end user and the organization?
 
Even in a small project, these responsibilities exist and scale up in professional work.
 
- **To the end user:** build software that is reliable, honest about its limits, and safe. If a learning agent were making decisions that affect people, I would need to test it thoroughly, consider edge cases and failure modes, and avoid overstating how well it works. A model that looks good on average can still fail in important situations.
- **To the organization:** report results honestly, document my work so others can understand and maintain it, give credit for code and ideas I didn't write (like the provided starter classes), protect data and intellectual property, and raise concerns early when I see risks in a design or deadline.
- **To the broader public:** consider fairness, privacy, and unintended consequences. Systems that learn from data or experience can behave in unexpected ways, so computer scientists have a duty to anticipate harm rather than only chase performance.
 
The technical work and the ethical work go together. Writing code that passes a test matters, but so does making sure it is trustworthy and that I can clearly explain how and why it works.
 
## Tech Stack
 
- Python 3.11
- TensorFlow / Keras
- NumPy
- Matplotlib
- Jupyter Notebook

 
