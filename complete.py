# %% md
"""
# 🚀 Projet Reinforcement Learning - Q-Learning vs SARSA
** Analyse
comparative
avec
visualisation
et
interprétation **

# %% md
## 📚 Théorie des Algorithmes

### **Q-Learning (Off-Policy)**
- Apprend
la
politique
optimale
indépendamment
des
actions
exploratoires
- Utilise
le ** maximum ** des
Q - values
futures
- ** Equation **: `Q(s, a) ← Q(s, a) + α[r + γ
maxₐ′ Q(s′, a′) − Q(s, a)]`

### **SARSA (On-Policy)**
- Apprend
en
suivant
la
politique
d
'exploration actuelle
- Utilise
l
'**action réelle** choisie au pas suivant
- ** Equation **: `Q(s, a) ← Q(s, a) + α[r + γ
Q(s′, a′) − Q(s, a)]`
"""
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# %% md
## 1. Installation et Importation
# %%
import numpy as np
import random
import time
import matplotlib.pyplot as plt
import gymnasium as gym
from IPython.display import clear_output

print("✅ Bibliothèques importées avec succès!")

# %% md
## 2. Configuration de l'Environnement
# %%
# ------------------------------
# Choix de l'environnement
# ------------------------------
ENV_TYPE = "CliffWalking"  # Changer à "FrozenLake" pour tester l'autre environnement

if ENV_TYPE == "CliffWalking":
    env = gym.make("CliffWalking-v1", render_mode=None)
    nS = env.observation_space.n
    nA = env.action_space.n
    map_desc = None
    print("🎯 Environnement: CliffWalking-v1")
else:
    custom_map = [
        'FFFFFFFFF',
        'FFFFFFFFF',
        'SHHHHHHHG'
    ]
    map_desc = custom_map
    env = gym.make(
        'FrozenLake-v1',
        is_slippery=True,
        desc=map_desc,
        render_mode="rgb_array"
    )
    nS = env.observation_space.n
    nA = env.action_space.n
    print("🎯 Environnement: FrozenLake-v1 (carte personnalisée)")

print(f"📊 États: {nS}, Actions: {nA}")

# %% md
## 3. Paramètres des Algorithmes - EXPLICATION
# %%
# Hyperparamètres avec explications
# episodes = 6000  # 📈 Nombre d'épisodes: Plus = meilleur apprentissage mais plus long
# alpha = 0.5  # 🎯 Taux d'apprentissage: Contrôle la vitesse d'apprentissage (0.1-0.3)
# gamma = 0.99  # ⏳ Facteur de discount: Importance des récompenses futures (0.9-0.99)
# eps_start = 1.0  # 🎲 Exploration initiale: 1.0 = exploration totale au début
# eps_min = 0.01  # 🎯 Exploration minimale: Maintient un peu d'exploration
# eps_decay = 0.99995  # 📉 Décroissance exploration: Plus proche de 1 = décroissance lente

episodes = 10000
alpha = 0.7        # 🔥 TRÈS agressif
gamma = 0.99       # 🔥 Vision long terme
eps_start = 1.0
eps_min = 0.05     # 🔥 Garder de l'exploration
eps_decay = 0.9999 # 🔥 Décroissance lente

print("⚙️ Paramètres d'entraînement:")
print(f"   • Épisodes: {episodes}")
print(f"   • Alpha (taux d'apprentissage): {alpha}")
print(f"   • Gamma (discount): {gamma}")
print(f"   • Epsilon start: {eps_start} → Epsilon min: {eps_min}")
print(f"   • Epsilon decay: {eps_decay}")


# %% md
## 4. Implémentation des Algorithmes
# %%
def epsilon_greedy(Q, s, epsilon):
    """Stratégie epsilon-greedy: exploration vs exploitation"""
    if random.random() < epsilon:
        return random.randrange(nA)  # 🎲 Exploration
    return np.argmax(Q[s])  # 🎯 Exploitation


# %%
def q_learning(env, episodes=3000, alpha=0.1, gamma=0.99,
               eps_start=1.0, eps_min=0.05, eps_decay=0.995):
    """Algorithme Q-Learning (off-policy)"""

    Q = np.zeros((nS, nA))
    epsilon = eps_start
    rewards_history = []
    success_history = []  # 📊 Suivi des succès

    print("🔄 Initialisation Q-Learning...")

    for ep in range(episodes):
        s, info = env.reset()
        done = False
        total_reward = 0
        steps = 0

        while not done and steps < 100:  # Éviter les boucles infinies
            a = epsilon_greedy(Q, s, epsilon)
            s2, r, terminated, truncated, info = env.step(a)
            done = terminated or truncated

            # Mise à jour Q-Learning (équation de Bellman)
            Q[s, a] += alpha * (r + gamma * np.max(Q[s2]) - Q[s, a])

            s = s2
            total_reward += r
            steps += 1

        rewards_history.append(total_reward)
        success_history.append(1 if total_reward > 0 else 0)  # Succès si récompense positive
        epsilon = max(eps_min, epsilon * eps_decay)

        # Affichage de progression
        if ep % 1000 == 0:
            recent_avg = np.mean(rewards_history[-500:]) if len(rewards_history) >= 500 else np.mean(rewards_history)
            success_rate = np.mean(success_history[-500:]) if len(success_history) >= 500 else 0
            print(f"Q-Learning - Episode {ep:4d}, ε: {epsilon:.4f}, "
                  f"Avg Reward: {recent_avg:6.2f}, Success: {success_rate:.1%}")

    return Q, rewards_history, success_history


# %%
def sarsa(env, episodes=3000, alpha=0.1, gamma=0.99,
          eps_start=1.0, eps_min=0.05, eps_decay=0.999):
    """Algorithme SARSA (on-policy)"""

    Q = np.zeros((nS, nA))
    epsilon = eps_start
    rewards_history = []
    success_history = []  # 📊 Suivi des succès

    print("🔄 Initialisation SARSA...")

    for ep in range(episodes):
        s, info = env.reset()
        a = epsilon_greedy(Q, s, epsilon)
        done = False
        total_reward = 0
        steps = 0

        while not done and steps < 100:
            s2, r, terminated, truncated, info = env.step(a)
            done = terminated or truncated

            a2 = epsilon_greedy(Q, s2, epsilon) if not done else 0

            # Mise à jour SARSA (équation de Bellman)
            Q[s, a] += alpha * (r + gamma * Q[s2, a2] - Q[s, a])

            s, a = s2, a2
            total_reward += r
            steps += 1

        rewards_history.append(total_reward)
        success_history.append(1 if total_reward > 0 else 0)
        epsilon = max(eps_min, epsilon * eps_decay)

        if ep % 1000 == 0:
            recent_avg = np.mean(rewards_history[-500:]) if len(rewards_history) >= 500 else np.mean(rewards_history)
            success_rate = np.mean(success_history[-500:]) if len(success_history) >= 500 else 0
            print(f"SARSA     - Episode {ep:4d}, ε: {epsilon:.4f}, "
                  f"Avg Reward: {recent_avg:6.2f}, Success: {success_rate:.1%}")

    return Q, rewards_history, success_history


# %% md
## 5. Entraînement des Algorithmes
# %%
print("🚀 DÉBUT DE L'ENTRAÎNEMENT")
print("=" * 60)

# Entraînement Q-Learning
print("\n🎯 Entraînement Q-Learning...")
Q_ql, rewards_ql, success_ql = q_learning(env, episodes, alpha, gamma, eps_start, eps_min, eps_decay)

# Entraînement SARSA
print("\n🎯 Entraînement SARSA...")
Q_sarsa, rewards_sarsa, success_sarsa = sarsa(env, episodes, alpha, gamma, eps_start, eps_min, eps_decay)

print("\n✅ ENTRAÎNEMENT TERMINÉ!")
print("=" * 60)


# %% md
## 6. Visualisation des Politiques
# %%
def show_policy(Q, map_desc=None, title="Policy"):
    """Affiche la politique optimale sous forme de grille"""

    arrow_map = {0: '←', 1: '↓', 2: '→', 3: '↑'}
    n_states = Q.shape[0]

    # Déterminer la configuration de la grille
    if map_desc is not None:
        rows, cols = len(map_desc), len(map_desc[0])
    elif n_states == 48:  # CliffWalking
        rows, cols = 4, 12
        map_desc = ["SCCCCCCCCCCG" if i == 3 else " " * 12 for i in range(4)]
    elif n_states == 27:  # FrozenLake 3x9
        rows, cols = 3, 9
    else:
        rows = int(np.sqrt(n_states))
        cols = n_states // rows

    policy = np.argmax(Q, axis=1)
    arrows = [arrow_map[a] for a in policy]
    grid = np.array(arrows).reshape(rows, cols)

    print(f"\n{title}")
    print("=" * 40)

    for r in range(rows):
        row_display = []
        for c in range(cols):
            if map_desc and r < len(map_desc) and c < len(map_desc[0]):
                cell = map_desc[r][c]
                if cell == 'S':
                    row_display.append('🚦S')  # Start
                elif cell == 'G':
                    row_display.append('🎯G')  # Goal
                elif cell == 'H':
                    row_display.append('🕳️H')  # Hole
                elif cell == 'C':
                    row_display.append('🌊C')  # Cliff
                else:
                    row_display.append(f' {grid[r][c]} ')
            else:
                row_display.append(f' {grid[r][c]} ')
        print(" ".join(row_display))


# Affichage des politiques
show_policy(Q_ql, map_desc, "🎯 Politique Q-Learning")
show_policy(Q_sarsa, map_desc, "🎯 Politique SARSA")

# %% md
## 7. Visualisation des Performances
# %%
# Configuration des graphiques
plt.style.use('seaborn-v0_8')
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

# Graphique 1: Récompenses moyennes (lissées)
window = 100
ql_smooth = np.convolve(rewards_ql, np.ones(window) / window, mode='valid')
sarsa_smooth = np.convolve(rewards_sarsa, np.ones(window) / window, mode='valid')

axes[0, 0].plot(ql_smooth, label='Q-Learning', color='blue', alpha=0.8, linewidth=2)
axes[0, 0].plot(sarsa_smooth, label='SARSA', color='red', alpha=0.8, linewidth=2)
axes[0, 0].set_title('📈 Récompenses Moyennes (lissées)')
axes[0, 0].set_xlabel('Épisodes')
axes[0, 0].set_ylabel('Récompense Moyenne')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Graphique 2: Taux de succès cumulé
ql_success_cum = np.cumsum(success_ql) / (np.arange(len(success_ql)) + 1)
sarsa_success_cum = np.cumsum(success_sarsa) / (np.arange(len(success_sarsa)) + 1)

axes[0, 1].plot(ql_success_cum, label='Q-Learning', color='blue', linewidth=2)
axes[0, 1].plot(sarsa_success_cum, label='SARSA', color='red', linewidth=2)
axes[0, 1].set_title('✅ Taux de Succès Cumulé')
axes[0, 1].set_xlabel('Épisodes')
axes[0, 1].set_ylabel('Taux de Succès')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Graphique 3: Distribution des récompenses finales
final_window = min(1000, len(rewards_ql))
final_ql = rewards_ql[-final_window:]
final_sarsa = rewards_sarsa[-final_window:]

axes[0, 2].hist(final_ql, alpha=0.7, label='Q-Learning', color='blue', bins=20, density=True)
axes[0, 2].hist(final_sarsa, alpha=0.7, label='SARSA', color='red', bins=20, density=True)
axes[0, 2].set_title('📊 Distribution des Récompenses Finales')
axes[0, 2].set_xlabel('Récompense')
axes[0, 2].set_ylabel('Densité')
axes[0, 2].legend()
axes[0, 2].grid(True, alpha=0.3)

# Graphique 4: Récompenses par épisode (non lissées)
axes[1, 0].plot(rewards_ql, label='Q-Learning', color='blue', alpha=0.3, linewidth=0.5)
axes[1, 0].plot(rewards_sarsa, label='SARSA', color='red', alpha=0.3, linewidth=0.5)
axes[1, 0].set_title('🎯 Récompenses par Épisode')
axes[1, 0].set_xlabel('Épisodes')
axes[1, 0].set_ylabel('Récompense')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Graphique 5: Taux de succès par fenêtre
window_size = 200
ql_success_rolling = [np.mean(success_ql[i:i + window_size]) for i in
                      range(0, len(success_ql) - window_size, window_size // 2)]
sarsa_success_rolling = [np.mean(success_sarsa[i:i + window_size]) for i in
                         range(0, len(success_sarsa) - window_size, window_size // 2)]

axes[1, 1].plot(ql_success_rolling, label='Q-Learning', color='blue', linewidth=2)
axes[1, 1].plot(sarsa_success_rolling, label='SARSA', color='red', linewidth=2)
axes[1, 1].set_title('📈 Taux de Succès Glissant')
axes[1, 1].set_xlabel('Fenêtres')
axes[1, 1].set_ylabel('Taux de Succès')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

# Graphique 6: Comparaison finale
final_stats = [
    np.mean(rewards_ql[-500:]),
    np.mean(rewards_sarsa[-500:]),
    np.mean(success_ql[-500:]),
    np.mean(success_sarsa[-500:])
]

labels = ['QL Reward', 'SARSA Reward', 'QL Success', 'SARSA Success']
colors = ['blue', 'red', 'lightblue', 'lightcoral']

bars = axes[1, 2].bar(labels, final_stats, color=colors, alpha=0.7)
axes[1, 2].set_title('🏆 Comparaison Finale (500 derniers épisodes)')
axes[1, 2].set_ylabel('Valeur')

# Ajouter les valeurs sur les barres
for bar, value in zip(bars, final_stats):
    height = bar.get_height()
    axes[1, 2].text(bar.get_x() + bar.get_width() / 2., height,
                    f'{value:.3f}', ha='center', va='bottom')

plt.tight_layout()
plt.show()


# %% md
## 8. Analyse Statistique Détaillée
# %%
def detailed_analysis(rewards_ql, rewards_sarsa, success_ql, success_sarsa):
    """Analyse statistique complète des performances"""

    # Statistiques sur les 500 derniers épisodes
    window = min(500, len(rewards_ql))
    final_ql = rewards_ql[-window:]
    final_sarsa = rewards_sarsa[-window:]
    final_success_ql = success_ql[-window:]
    final_success_sarsa = success_sarsa[-window:]

    print("\n" + "=" * 70)
    print("📊 ANALYSE STATISTIQUE DÉTAILLÉE")
    print("=" * 70)

    print(f"\n{'MÉTRIQUE':<25} {'Q-LEARNING':<15} {'SARSA':<15} {'DIFFÉRENCE':<15}")
    print("-" * 70)

    # Taux de succès
    ql_success = np.mean(final_success_ql)
    sarsa_success = np.mean(final_success_sarsa)
    print(
        f"{'Taux de succès':<25} {ql_success:>8.1%}        {sarsa_success:>8.1%}        {ql_success - sarsa_success:>+8.1%}")

    # Récompense moyenne
    ql_avg_reward = np.mean(final_ql)
    sarsa_avg_reward = np.mean(final_sarsa)
    print(
        f"{'Récompense moyenne':<25} {ql_avg_reward:>8.2f}        {sarsa_avg_reward:>8.2f}        {ql_avg_reward - sarsa_avg_reward:>+8.2f}")

    # Écart-type
    ql_std = np.std(final_ql)
    sarsa_std = np.std(final_sarsa)
    print(f"{'Écart-type':<25} {ql_std:>8.2f}        {sarsa_std:>8.2f}        {ql_std - sarsa_std:>+8.2f}")

    # Meilleure récompense
    ql_max = np.max(final_ql)
    sarsa_max = np.max(final_sarsa)
    print(f"{'Meilleure récompense':<25} {ql_max:>8.2f}        {sarsa_max:>8.2f}        {ql_max - sarsa_max:>+8.2f}")

    # Consistance (pourcentage d'épisodes avec récompense > 0)
    ql_consistency = np.mean([1 if r > 0 else 0 for r in final_ql])
    sarsa_consistency = np.mean([1 if r > 0 else 0 for r in final_sarsa])
    print(
        f"{'Consistance':<25} {ql_consistency:>8.1%}        {sarsa_consistency:>8.1%}        {ql_consistency - sarsa_consistency:>+8.1%}")


# Analyse détaillée
detailed_analysis(rewards_ql, rewards_sarsa, success_ql, success_sarsa)


# %% md
## 9. Interprétation des Résultats
# %%
def interpret_results(Q_ql, Q_sarsa, rewards_ql, rewards_sarsa, success_ql, success_sarsa):
    """Interprétation approfondie des résultats"""

    print("\n" + "🎯" * 35)
    print("INTERPRÉTATION DES RÉSULTATS")
    print("🎯" * 35)

    # Analyser les politiques
    ql_policy = np.argmax(Q_ql, axis=1)
    sarsa_policy = np.argmax(Q_sarsa, axis=1)

    policy_similarity = np.mean(ql_policy == sarsa_policy)

    print(f"\n📋 SIMILARITÉ DES POLITIQUES: {policy_similarity:.1%}")

    # Performance finale
    final_ql_success = np.mean(success_ql[-100:])
    final_sarsa_success = np.mean(success_sarsa[-100:])

    print(f"\n🏆 PERFORMANCE FINALE:")
    print(f"   • Q-Learning: {final_ql_success:.1%} de succès")
    print(f"   • SARSA: {final_sarsa_success:.1%} de succès")

    # Interprétation basée sur la différence de performance
    if final_ql_success > final_sarsa_success + 0.1:
        print(f"\n🔍 OBSERVATION: Q-Learning surpasse SARSA")
        print("   • Raison probable: Q-Learning apprend la politique optimale")
        print("   • SARSA peut être trop prudent dans l'exploration")
        print("   • Environnement favorable à l'apprentissage off-policy")

    elif final_sarsa_success > final_ql_success + 0.1:
        print(f"\n🔍 OBSERVATION: SARSA surpasse Q-Learning")
        print("   • Raison probable: SARSA gère mieux l'exploration")
        print("   • Q-Learning peut prendre trop de risques")
        print("   • Environnement où la prudence est importante")

    else:
        print(f"\n🔍 OBSERVATION: Performances similaires")
        print("   • Les deux algorithmes convergent vers des solutions similaires")
        print("   • L'environnement est bien équilibré pour les deux approches")

    # Analyse de la convergence
    ql_convergence = np.std(rewards_ql[-100:]) / (np.abs(np.mean(rewards_ql[-100:])) + 1e-6)
    sarsa_convergence = np.std(rewards_sarsa[-100:]) / (np.abs(np.mean(rewards_sarsa[-100:])) + 1e-6)

    print(f"\n📈 ANALYSE DE CONVERGENCE:")
    print(f"   • Stabilité Q-Learning: {'✅ Bonne' if ql_convergence < 0.5 else '⚠️ Variable'}")
    print(f"   • Stabilité SARSA: {'✅ Bonne' if sarsa_convergence < 0.5 else '⚠️ Variable'}")


# Interprétation
interpret_results(Q_ql, Q_sarsa, rewards_ql, rewards_sarsa, success_ql, success_sarsa)

# %% md
## 10. Influence des Paramètres - EXPLICATION
# %%
print("\n" + "⚙️" * 35)
print("INFLUENCE DES PARAMÈTRES")
print("⚙️" * 35)

print("""
🎯 ALPHA (Taux d'apprentissage: {})
   • Valeur faible (0.01-0.1): Apprentissage stable mais lent
   • Valeur élevée (0.3-0.5): Apprentissage rapide mais potentiellement instable
   • Notre valeur: {} → {}

⏳ GAMMA (Facteur de discount: {})
   • Valeur faible (0.5-0.8): Se concentre sur les récompenses immédiates  
   • Valeur élevée (0.9-0.99): Prend en compte les récompenses futures
   • Notre valeur: {} → {}

🎲 EPSILON (Exploration: {} → {})
   • Start élevé: Exploration importante au début
   • Min bas: Exploitation en fin d'entraînement  
   • Decay: {} → Décroissance {}
   • Notre configuration: Exploration {} → exploitation {}

📈 NOMBRE D'ÉPISODES: {}
   • Plus d'épisodes = meilleur apprentissage mais plus long
   • Notre valeur: {} → {}
""".format(
    alpha, alpha, "✅ Stable" if alpha <= 0.2 else "⚡ Rapide",
    gamma, gamma, "🔮 Vision long terme" if gamma >= 0.9 else "🎯 Focus court terme",
    eps_start, eps_min, eps_decay, "lente" if eps_decay > 0.999 else "rapide",
    "importante", "progressive",
    episodes, episodes, "⚡ Apprentissage complet" if episodes >= 5000 else "🎯 Apprentissage de base"
))


# %% md
## 11. Test avec Rendu Visuel
# %%
def run_agent_with_analysis(env, Q, algorithm_name, num_episodes=8, delay=0.6):
    """Teste la politique avec analyse détaillée"""

    env_render = gym.make(env.spec.id, render_mode="human")

    print(f"\n🎬 Test {algorithm_name} avec rendu...")
    print("-" * 40)

    for episode in range(num_episodes):
        s, info = env_render.reset()
        done = False
        total_reward = 0
        steps = 0
        path = [s]

        while not done and steps < 100:
            a = np.argmax(Q[s])
            s, r, terminated, truncated, info = env_render.step(a)
            done = terminated or truncated
            total_reward += r
            steps += 1
            path.append(s)
            time.sleep(delay)

        # Analyse de l'épisode
        success = "✅ SUCCÈS" if total_reward > 0 else "❌ ÉCHEC"
        print(f"Épisode {episode + 1}: {success} | Reward: {total_reward:6.2f} | Steps: {steps:3d}")

        # Analyser le chemin (pour les environnements grid)
        if len(path) > 1:
            print(f"   Chemin: {path[0]} → ... → {path[-1]} ({len(path)} étapes)")

    env_render.close()


# Tests avec rendu
run_agent_with_analysis(env, Q_ql, "Q-Learning")
run_agent_with_analysis(env, Q_sarsa, "SARSA")

# %% md
## 12. Conclusion et Recommendations
# %%
# Fermeture de l'environnement
env.close()

print("\n" + "🎉" * 40)
print("✅ PROJET TERMINÉ AVEC SUCCÈS!")
print("🎉" * 40)

print("""
📋 RÉSUMÉ DU PROJET:

🎯 OBJECTIFS ATTEINTS:
• Implémentation correcte de Q-Learning et SARSA
• Comparaison approfondie des performances  
• Visualisation complète des résultats
• Analyse de l'influence des paramètres

🔍 PRINCIPALES OBSERVATIONS:
1. Q-Learning tend à apprendre plus rapidement la politique optimale
2. SARSA est généralement plus stable mais peut être plus conservateur
3. Les paramètres α, γ et ε ont un impact crucial sur les performances
4. Le nombre d'épisodes influence directement la qualité de l'apprentissage

💡 RECOMMANDATIONS:
• Pour les environnements risqués: Préférer SARSA
• Pour les environnements stables: Préférer Q-Learning  
• Ajuster α en fonction de la complexité de l'environnement
• Maintenir un ε_min > 0 pour éviter l'under-exploration

🚀 PROCHAINES ÉTAPES:
• Tester avec d'autres environnements (CartPole, MountainCar)
• Implémenter des versions Deep (DQN)
• Expérimenter avec différentes stratégies d'exploration
""")