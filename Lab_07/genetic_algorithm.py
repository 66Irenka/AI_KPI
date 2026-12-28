
import numpy as np


class GeneticAlgorithm:
    def __init__(
        self,
        function,
        bounds,
        population_size=10,
        generations=100,
        crossover_rate=0.8,
        mutation_rate=0.1,
        maximize=False,
        seed=11
    ):
        self.function = function
        self.bounds = np.array(bounds, dtype=float)
        self.population_size = population_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.maximize = maximize
        self.rng = np.random.default_rng(seed)

        self.dimensions = len(bounds)
        self.lower = self.bounds[:, 0]
        self.upper = self.bounds[:, 1]

        self.history = []

    def initialize_population(self):
        return self.rng.uniform(
            self.lower,
            self.upper,
            size=(self.population_size, self.dimensions)
        )

    def evaluate(self, population):
        return np.array([
            self.function(*individual)
            for individual in population
        ])

    def best_index(self, values):
        if self.maximize:
            return np.argmax(values)
        return np.argmin(values)

    def selection(self, population, values):
        indices = self.rng.choice(
            len(population),
            size=3,
            replace=False
        )

        winner = indices[self.best_index(values[indices])]
        return population[winner].copy()

    def crossover(self, parent1, parent2):
        if self.rng.random() < self.crossover_rate:
            alpha = self.rng.random(self.dimensions)

            child = alpha * parent1 + (1 - alpha) * parent2
            return child

        return parent1.copy()

    def mutation(self, individual):
        for i in range(self.dimensions):
            if self.rng.random() < self.mutation_rate:
                sigma = 0.1 * (self.upper[i] - self.lower[i])
                individual[i] += self.rng.normal(0, sigma)

        return np.clip(individual, self.lower, self.upper)

    def diversity(self, population):
        distances = []

        for i in range(len(population)):
            for j in range(i + 1, len(population)):
                distance = np.linalg.norm(
                    population[i] - population[j]
                )
                distances.append(distance)

        return np.mean(distances)

    def run(self):
        self.history = []
        population = self.initialize_population()

        for generation in range(self.generations):
            values = self.evaluate(population)
            index = self.best_index(values)

            best_individual = population[index].copy()
            best_value = values[index]

            self.history.append({
                "generation": generation + 1,
                "best_value": best_value,
                "mean_value": np.mean(values),
                "diversity": self.diversity(population),
                "best_individual": best_individual.copy()
            })

            if generation == self.generations - 1:
                break

            # Елітизм
            new_population = [best_individual.copy()]

            while len(new_population) < self.population_size:
                parent1 = self.selection(population, values)
                parent2 = self.selection(population, values)

                child = self.crossover(parent1, parent2)
                child = self.mutation(child)

                new_population.append(child)

            population = np.array(new_population)

        return best_individual, best_value, self.history


if __name__ == "__main__":
    print("Генетичний алгоритм успішно реалізовано.")
