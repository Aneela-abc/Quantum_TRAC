# Algorithm outlines

## Algorithm 1: Quantum trust proxy
1. Normalize four node attributes to [0,1].
2. Initialize a four-qubit zero state.
3. Apply RY and RZ feature rotations.
4. Apply a ring of CNOT entanglers.
5. Measure Pauli-Z expectations.
6. Aggregate and clip the expectations into a [0,1] proxy.

## Algorithm 2: Quantum-amplitude pheromone routing
1. Normalize candidate route costs and obtain quantum trust scores.
2. Initialize one angle per route.
3. Convert angles to sampling probabilities using squared sine amplitudes.
4. Sample route candidates.
5. Select the sampled route with the lowest trust-aware cost.
6. Update amplitude angles using route quality and the selected route.
7. Repeat and return the highest-probability candidate.

## Algorithm 3: QAOA-style route selection
1. Map candidate route costs to computational basis states.
2. Initialize a uniform superposition.
3. Apply a diagonal cost phase.
4. Apply X-mixer rotations.
5. Repeat for the chosen number of layers.
6. Measure the state and select the minimum-cost candidate with highest probability.
