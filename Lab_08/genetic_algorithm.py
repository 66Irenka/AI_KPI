import numpy as np

from components import (
    BOARD_WIDTH,
    BOARD_HEIGHT,
    N_COMPONENTS,
    WIDTHS,
    HEIGHTS
)

from fitness import (
    fitness,
    repair_positions,
    total_overlap,
    total_wire_length
)


class GeneticAlgorithm:

    def __init__(
        self,
        population_size=100,
        generations=500,
        crossover_rate=0.9,
        mutation_rate=0.2,
        tournament_size=3,
        elite_size=2,
        patience=100,
        seed=11
    ):
        self.population_size = population_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.tournament_size = tournament_size
        self.elite_size = elite_size
        self.patience = patience

        self.rng = np.random.default_rng(seed)

    def initialize_population(self):
        """Формування початкової популяції."""

        population = np.empty(
            (self.population_size, N_COMPONENTS, 2)
        )

        population[:, :, 0] = self.rng.uniform(
            WIDTHS / 2,
            BOARD_WIDTH - WIDTHS / 2,
            size=(self.population_size, N_COMPONENTS)
        )

        population[:, :, 1] = self.rng.uniform(
            HEIGHTS / 2,
            BOARD_HEIGHT - HEIGHTS / 2,
            size=(self.population_size, N_COMPONENTS)
        )

        return population

    def evaluate(self, population):
        """Оцінювання пристосованості популяції."""

        return np.array([
            fitness(individual)
            for individual in population
        ])

    def selection(self, population, scores):
        """Турнірна селекція."""

        indices = self.rng.choice(
            len(population),
            size=self.tournament_size,
            replace=False
        )

        winner = indices[np.argmin(scores[indices])]

        return population[winner].copy()

    def crossover(self, parent1, parent2):
        """Рівномірне схрещування за компонентами."""

        if self.rng.random() < self.crossover_rate:

            mask = self.rng.random(N_COMPONENTS) < 0.5

            child = np.where(
                mask[:, None],
                parent1,
                parent2
            )

        else:
            child = parent1.copy()

        return child

    def mutation(self, individual, generation):
        """Гаусова мутація зі змінним масштабом."""

        child = individual.copy()

        progress = generation / max(
            1, self.generations - 1
        )

        sigma = 8.0 * (1 - progress) + 0.5 * progress

        mask = (
            self.rng.random(N_COMPONENTS)
            < self.mutation_rate
        )

        noise = self.rng.normal(
            0,
            sigma,
            size=(N_COMPONENTS, 2)
        )

        child[mask] += noise[mask]

        return repair_positions(child)

    def diversity(self, population):
        """Оцінювання різноманітності популяції."""

        flattened = population.reshape(
            len(population), -1
        )

        return float(
            np.mean(np.std(flattened, axis=0))
        )

    def run(self):
        """Основний цикл генетичного алгоритму."""

        population = self.initialize_population()

        scores = self.evaluate(population)

        initial_best = population[
            np.argmin(scores)
        ].copy()

        best_individual = initial_best.copy()
        best_score = fitness(best_individual)

        history = []
        no_improvement = 0

        stop_reason = (
            "Досягнуто максимальної кількості поколінь"
        )

        for generation in range(self.generations):

            scores = self.evaluate(population)

            best_index = np.argmin(scores)

            current_best = population[best_index]
            current_score = scores[best_index]

            if current_score < best_score:

                improvement = best_score - current_score

                best_score = float(current_score)
                best_individual = current_best.copy()

                if improvement > 1e-8:
                    no_improvement = 0
                else:
                    no_improvement += 1

            else:
                no_improvement += 1

            overlap = total_overlap(best_individual)
            wire_length = total_wire_length(best_individual)

            history.append({
                "generation": generation + 1,
                "best_fitness": best_score,
                "mean_fitness": float(np.mean(scores)),
                "overlap": overlap,
                "wire_length": wire_length,
                "diversity": self.diversity(population)
            })

            if (
                generation == 0
                or (generation + 1) % 50 == 0
            ):
                print(
                    f"Покоління {generation + 1:3d} | "
                    f"Цільова функція: {best_score:.6f} | "
                    f"Перекриття: {overlap:.4f} мм² | "
                    f"Довжина: {wire_length:.2f} мм"
                )

            if (
                no_improvement >= self.patience
                and overlap <= 1e-9
            ):
                stop_reason = (
                    "Відсутність суттєвого покращення "
                    "протягом заданої кількості поколінь"
                )
                break

            if generation == self.generations - 1:
                break

            # Елітний відбір
            elite_indices = np.argsort(scores)[
                :self.elite_size
            ]

            new_population = [
                population[i].copy()
                for i in elite_indices
            ]

            # Формування нового покоління
            while len(new_population) < self.population_size:

                parent1 = self.selection(
                    population, scores
                )

                parent2 = self.selection(
                    population, scores
                )

                child = self.crossover(parent1, parent2)

                child = self.mutation(
                    child, generation
                )

                new_population.append(child)

            population = np.array(new_population)

        return (
            initial_best,
            best_individual,
            history,
            stop_reason
        )


if __name__ == "__main__":

    print("=" * 60)
    print("ТЕСТУВАННЯ ГЕНЕТИЧНОГО АЛГОРИТМУ")
    print("=" * 60)

    ga = GeneticAlgorithm()

    initial, best, history, reason = ga.run()

    print("\nРЕЗУЛЬТАТИ ОПТИМІЗАЦІЇ")

    print(f"Кількість поколінь: {len(history)}")
    print(f"Причина зупинки: {reason}")

    print("\nПочаткове розміщення:")
    print(f"Перекриття: {total_overlap(initial):.4f} мм²")
    print(f"Довжина з'єднань: {total_wire_length(initial):.4f} мм")
    print(f"Цільова функція: {fitness(initial):.6f}")

    print("\nОптимізоване розміщення:")
    print(f"Перекриття: {total_overlap(best):.4f} мм²")
    print(f"Довжина з'єднань: {total_wire_length(best):.4f} мм")
    print(f"Цільова функція: {fitness(best):.6f}")

    print("\nКоординати центрів радіоелементів:")

    for i, (x, y) in enumerate(best, start=1):
        print(f"E{i}: x = {x:.4f}, y = {y:.4f}")
