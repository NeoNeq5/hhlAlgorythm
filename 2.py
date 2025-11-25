#################### importing ####################################
from qiskit import QuantumCircuit, transpile
from qiskit.visualization import plot_histogram
from qiskit import QuantumRegister, ClassicalRegister
from qiskit_aer import AerSimulator
from qiskit.quantum_info import Statevector
from matplotlib import pyplot as plt
from pylatexenc import *
from qiskit.circuit.library import QFT
import numpy as np
from numpy import pi
from matplotlib import pyplot as plt
#################### initializing #################################
#################### initializing (part (a)) #####################
######## no of qubits in each register#########
n_a = 1 ## ancilla
n_l = 2 ## clock register
n_b = 1 ## input vector
#################### initializing (part (b)) #####################
######## initializing all registers ##########
b = QuantumRegister(n_b, name='b')
clock = QuantumRegister(n_l, name='clock')
ancilla = QuantumRegister(n_a, name='ancilla')
measurement = ClassicalRegister(2, name='c')
hhl = QuantumCircuit(ancilla, clock, b, measurement)

hhl.barrier()
#################### Encoding b ###################################
hhl.x(b)

hhl.barrier()
#################### Quantum Phase Estimation #####################
######## Applying controlled rotations ######
hhl.h(clock)
hhl.cu(-pi/2,-pi/2, pi/2, 3/4*pi, clock[0], b, label='U')
hhl.cu(pi, 0, pi, 0, clock[1], b, label=r'$U^2$')
hhl.barrier()
####### Inverse Quantum Fourier Transform ###
hhl.h(clock[1])
hhl.cp(-np.pi/2, clock[0], clock[1])
hhl.h(clock[0])
hhl.swap(clock[0], clock[1])

hhl.barrier()
#################### ancilla rotation #############################
hhl.cry(pi, clock[0], ancilla)
hhl.cry(pi/3, clock[1], ancilla)

hhl.barrier()
#################### ancilla measurement ##########################
hhl.measure(ancilla, measurement[0])

hhl.barrier()
#################### inverse QPE ##################################
######## Quantum Fourier Transform ###########
hhl.swap(clock[0], clock[1])
hhl.h(clock[0])
hhl.cp(np.pi/2, clock[0], clock[1])
hhl.h(clock[1])
hhl.barrier()
######## Applying controlled rotations ######
hhl.cu(pi, 0, pi, 0, clock[1], b, label=r'$U^2$ inv')
hhl.cu(-pi/2, pi/2,-pi/2,-3/4*pi, clock[0], b, label='U inv')
hhl.h(clock)
#
hhl.barrier()
#################### measure x ####################################
hhl.measure(b[0], measurement[1])

#################### labelling ####################################
fig = plt.figure(figsize=(16, 8))
ax = fig.add_subplot()
height = 0.8
ax.text(0.5, height, 'State preparation', size=8)
ax.text(4.5, height, 'QPE', size=8)
ax.text(10, height, 'Inverse QFT', size=8)
ax.text(14, height, 'Controlled Rotation', size=8)
ax.text(4,-5.5, 'QFT', size=8)
ax.text(10,-5.5, 'Inverse QPE', size=8)
hhl.draw(output='mpl', fold=17)


simulator = AerSimulator()
circ = transpile(hhl, simulator)
result = simulator.run(circ,shots=2137).result()
counts = result.get_counts(circ)
plot_histogram(counts, title='Bell-State counts')

# Wyświetlenie
plt.show()
