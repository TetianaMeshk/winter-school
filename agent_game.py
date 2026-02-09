import gymnasium as gym
import numpy as np
import random
import matplotlib.pyplot as plt

# 1. Використовуємо актуальну версію середовища
env = gym.make('CliffWalking-v1', render_mode=None)

# 2. Параметри Q-learning
learning_rate = 0.1
discount_factor = 0.99
epsilon = 1.0
epsilon_decay = 0.9995
epsilon_min = 0.01
num_episodes = 5000

# 3. Ініціалізація Q-таблиці (ненавчена - всі нулі)
num_states = env.observation_space.n
num_actions = env.action_space.n
q_table = np.zeros((num_states, num_actions))

# Функція для відтворення одного епізоду
def run_episode(env, q_table, is_trained=True, max_steps=100):
    state, info = env.reset()
    total_reward = 0
    steps = 0
    terminated = False
    truncated = False
    
    while not (terminated or truncated) and steps < max_steps:
        # Для навченого агента - вибираємо найкращу дію, для ненавченого - випадкову
        if not is_trained:
            action = env.action_space.sample()
        else:
            action = np.argmax(q_table[state])
        
        next_state, reward, terminated, truncated, info = env.step(action)
        
        state = next_state
        total_reward += reward
        steps += 1
    
    return total_reward, steps, (terminated or truncated)

# 4. Демонстрація ненавченого агента (1 раз)
print("=" * 60)
print("ДЕМОНСТРАЦІЯ НЕНАВЧЕНОГО АГЕНТА")
print("=" * 60)
print("Ненавчений агент буде виконувати випадкові дії.")
print("Натисніть Enter, щоб побачити демонстрацію...")
input()

test_env = gym.make('CliffWalking-v1', render_mode='human')
total_reward, steps, completed = run_episode(test_env, q_table, is_trained=False, max_steps=50)
test_env.close()
print(f"Результат ненавченого агента: винагорода = {total_reward}, кроків = {steps}, завершено = {completed}")

# 5. Навчання агента
print("\n" + "=" * 60)
print("НАВЧАННЯ АГЕНТА")
print("=" * 60)
print(f"Розпочинається навчання на {num_episodes} епізодів...")
print("Натисніть Enter, щоб розпочати навчання...")
input()

episode_rewards = []
episode_lengths = []

print("\nПочаток навчання...")
for episode in range(num_episodes):
    state, info = env.reset()
    total_reward = 0
    steps = 0
    terminated = False
    truncated = False

    while not (terminated or truncated):
        # Вибір дії: дослідження або використання
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(q_table[state])

        # Виконання дії
        next_state, reward, terminated, truncated, info = env.step(action)
        
        # Оновлення Q-таблиці
        old_value = q_table[state, action]
        next_max = np.max(q_table[next_state])
        new_value = old_value + learning_rate * (reward + discount_factor * next_max - old_value)
        q_table[state, action] = new_value

        state = next_state
        total_reward += reward
        steps += 1

    episode_rewards.append(total_reward)
    episode_lengths.append(steps)
    
    # Зменшення epsilon
    epsilon = max(epsilon_min, epsilon * epsilon_decay)
    
    if episode % 1000 == 0:
        print(f"Епізод {episode:4d}, середня винагорода: {np.mean(episode_rewards[-100:]):.2f}, epsilon: {epsilon:.3f}")

env.close()
print("Навчання завершено!")

# 6. Візуалізація результатів навчання
print("\n" + "=" * 60)
print("РЕЗУЛЬТАТИ НАВЧАННЯ")
print("=" * 60)

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(episode_rewards)
plt.xlabel('Епізод')
plt.ylabel('Винагорода')
plt.title('Винагороди за епізод')
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
window_size = 100
moving_average = [np.mean(episode_rewards[max(0, i-window_size):i+1]) 
                  for i in range(len(episode_rewards))]
plt.plot(moving_average, color='red')
plt.xlabel('Епізод')
plt.ylabel('Середня винагорода')
plt.title(f'Ковзне середнє (вікно={window_size})')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# 7. Демонстрація навченого агента (1 раз)
print("\n" + "=" * 60)
print("ДЕМОНСТРАЦІЯ НАВЧЕНОГО АГЕНТА")
print("=" * 60)
print("Навчений агент використовує оптимальну політику з Q-таблиці.")
print("Натисніть Enter, щоб побачити демонстрацію...")
input()

test_env = gym.make('CliffWalking-v1', render_mode='human')
total_reward, steps, completed = run_episode(test_env, q_table, is_trained=True, max_steps=100)
test_env.close()
print(f"Результат навченого агента: винагорода = {total_reward}, кроків = {steps}, завершено = {completed}")

# 8. Відображення оптимальної політики
print("\n" + "=" * 60)
print("ОПТИМАЛЬНА ПОЛІТИКА")
print("=" * 60)
print("Перші 4 рядки сітки (всього 48 станів):")
action_symbols = ['←', '↓', '→', '↑']
for state in range(48):
    best_action = np.argmax(q_table[state])
    print(f"Стан {state:2d}: {action_symbols[best_action]}", end=' ')
    if (state + 1) % 12 == 0:
        print()

# 9. Порівняння результатів
print("\n" + "=" * 60)
print("ПОРІВНЯННЯ РЕЗУЛЬТАТІВ")
print("=" * 60)
print(f"Ненавчений агент: винагорода = {total_reward}, кроків = {steps}")
print(f"Оптимальний результат: винагорода ≈ -13, кроків ≈ 13")
print("=" * 60)
print("Програма завершена!")