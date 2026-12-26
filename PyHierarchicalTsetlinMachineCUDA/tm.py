# Copyright (c) 2026 Ole-Christoffer Granmo and the University of Agder

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from collections import deque
import ctypes
import numpy as np

import PyHierarchicalTsetlinMachineCUDA.kernels as kernels

import pycuda.curandom as curandom
import pycuda.driver as cuda
import pycuda.autoprimaryctx
from pycuda.compiler import SourceModule, compile as cuda_compile
from pycuda import gpuarray
from pycuda.gpuarray import GPUArray 
import sys

from time import time

AND_GROUP = 0
AND_ALTERNATIVES = 1
OR_GROUP = 2
OR_ALTERNATIVES = 3
OR_GROUP_CONVOLUTION = 4

VANILLA_TM = 0
WEIGHTED_TM = 1
COALESCED_TM = 2

class _TreeTrainer:
	"""One block per learner for non-convolutional AND/OR trees."""
	def __init__(self, source, tm, owners, slots, device):
		self.capacity = 0
		self.threads = (owners + slots - 1) // slots
		offsets = [0]
		for size in tm.hierarchy_size[1:]:
			offsets.append(offsets[-1] + tm.number_of_clauses * size)
		if 4 * (offsets[-1] + 1) > device.max_shared_memory_per_block:
			return
		# All intermediate products and sums must be exact integers in float32.
		bound = 1
		for op, factor in tm.hierarchy_structure[1:]:
			factor = int(factor)
			if op in (AND_GROUP, AND_ALTERNATIVES):
				if bound > 1 and factor > 24:
					return
				bound **= factor
			else:
				bound *= factor
			if bound > 1 << 24:
				return

		source += "\n#define THREADS %d\n#define SLOTS %d\n#define VOTES %d\n" % (self.threads, slots, offsets[-1])
		for name, values in (("op", tm.hierarchy_structure_type), ("factor", tm.hierarchy_structure_factors),
				("offset", offsets)):
			source += "__constant__ int %s[] = {%s};\n" % (name, ", ".join(map(str, values)))
		module = SourceModule(source + kernels.code_train_tree, no_extern_c=True)
		self.kernel = module.get_function("train_tree")
		self.kernel.prepare("PPPPPPPPii")
		self.capacity = device.multiprocessor_count

	def launch(self, tm, X, Y, rows, completed, stream, learners):
		self.kernel.prepared_async_call((1, 1, 1), (self.threads, 1, 1), stream,
			tm.cuda_rng.state, tm.ta_state_hierarchy_gpu, tm.clause_weights_gpu,
			tm.vote_ptrs.gpudata, tm.class_sum_gpu, X, Y, completed, rows, tm.tm_type)


class _FlatTrainer:
	"""Cooperative launch and occupancy queries absent from PyCUDA."""
	def _call(self, name, *args):
		error = getattr(self.driver, name)(*args)
		if error:
			raise RuntimeError("%s failed with CUDA error %d" % (name, error))

	def __init__(self, source, clauses):
		self.driver = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
		device, supported = ctypes.c_int(), ctypes.c_int()
		self.capacity = 0
		self.shapes = {}
		self._call("cuCtxGetDevice", ctypes.byref(device))
		self._call("cuDeviceGetAttribute", ctypes.byref(supported), 95, device)  # COOPERATIVE_LAUNCH
		if not supported.value:
			return

		self.module, self.kernel = ctypes.c_void_p(), ctypes.c_void_p()
		self._call("cuModuleLoadData", ctypes.byref(self.module), cuda_compile(source, no_extern_c=True))
		self._call("cuModuleGetFunction", ctypes.byref(self.kernel), self.module, b"train_flat")
		self.sms = cuda.Context.get_device().multiprocessor_count
		maximum, active = ctypes.c_int(), ctypes.c_int()
		self._call("cuFuncGetAttribute", ctypes.byref(maximum), 0, self.kernel)  # MAX_THREADS_PER_BLOCK
		width = cuda.Context.get_device().warp_size
		while width <= maximum.value:
			blocks = (clauses + width - 1) // width
			self._call("cuOccupancyMaxActiveBlocksPerMultiprocessor", ctypes.byref(active),
				self.kernel, width, ctypes.c_size_t(0))
			capacity = self.sms * active.value // blocks
			if capacity:
				self.shapes[blocks, width] = capacity
			width *= 2
		self.capacity = max(self.shapes.values(), default=0)

	def __del__(self):
		if getattr(self, "module", None):
			self.driver.cuModuleUnload(self.module)

	def launch(self, tm, X, Y, rows, completed, stream, learners):
		# Spread the group across the SMs, subject to cooperative residency.
		shapes = [s for s, capacity in self.shapes.items() if capacity >= learners]
		blocks, width = min(shapes, key=lambda s: abs(s[0] * learners - self.sms))
		ptrs = (tm.cuda_rng.state, tm.ta_state_hierarchy_gpu, tm.clause_weights_gpu,
			*tm.hierarchy_votes, tm.class_sum_gpu, X, Y, completed)
		args = [ctypes.c_void_p(int(p)) for p in ptrs] + [ctypes.c_int(rows), ctypes.c_int(tm.tm_type)]
		params = (ctypes.c_void_p * len(args))(*(ctypes.addressof(a) for a in args))
		self._call("cuLaunchCooperativeKernel", self.kernel, blocks, 1, 1, width, 1, 1,
			0, ctypes.c_void_p(stream.handle), params)


def _train_group(pending):
	# All encoding and uploads precede training. Keep each learner's
	# buffers alive until its independent stream has completed.
	ready = cuda.Event()
	ready.record()
	streams = [cuda.Stream(flags=1) for _ in pending]
	try:
		for (tm, X, Y, rows, completed), stream in zip(pending, streams):
			stream.wait_for_event(ready)
			tm.trainer.launch(tm, X, Y, rows, completed, stream, len(pending))
	finally:
		for stream in streams:
			stream.synchronize()
	for tm, X, Y, rows, completed in pending:
		count = np.empty(1, np.int32)
		cuda.memcpy_dtoh(count, completed)
		tm.stop_clause = tm.number_of_clauses
		tm.clause_sweep_range_distribution[-1] = count[0]
		tm._train_rows(X, Y, rows, int(count[0]))
	pending.clear()


class CommonTsetlinMachine():

	def __init__(
			self,
			number_of_clauses,
			T,
			s,
			clause_sweep_range=None,
			local_update_p=False,
			q=1.0,
			type_ia_ii_ratio_clauses=1.0,
			type_ia_ii_ratio_weights=1.0,
			clause_weight_update_ratio=1.0,
			literal_budget=None,
			no_clipping=False,
			constant_update_p=0,
			binary_inference=False,
			and_group_normalization=False,
			clip_weights=False,
			hierarchy_structure=None,
			boost_true_positive_feedback=1,
			number_of_state_bits=8,
			append_negated=True,
			grid=(16*13,1,1),
			block=(128,1,1),
			seed=None
			):
		
		self.number_of_clauses = number_of_clauses
		self.number_of_state_bits = number_of_state_bits
		self.T = float(T)
		self.s = s
		if clause_sweep_range == None:
			self.clause_sweep_range = self.number_of_clauses
		else:
			self.clause_sweep_range = clause_sweep_range
		self.local_update_p = local_update_p
		self.q = q
		self.type_ia_ii_ratio_clauses = type_ia_ii_ratio_clauses
		self.type_ia_ii_ratio_weights = type_ia_ii_ratio_weights
		self.clause_weight_update_ratio = clause_weight_update_ratio
		self.literal_budget = literal_budget
		self.no_clipping = no_clipping
		self.constant_update_p = constant_update_p
		self.binary_inference = binary_inference
		self.and_group_normalization = and_group_normalization
		self.clip_weights = clip_weights
		self.hierarchy_structure = hierarchy_structure
		self.depth = len(hierarchy_structure)

		self.boost_true_positive_feedback = boost_true_positive_feedback
		self.append_negated = append_negated
		self.grid = grid
		self.block = block

		# Calculates the number of nodes at each level of the hierarchy
		self.hierarchy_size = [0] * (self.depth + 1)
		self.hierarchy_size[self.depth] = 1
		self.number_of_non_leaf_hierarchy_nodes = self.hierarchy_size[self.depth]
		for d in range(self.depth - 1):
			self.hierarchy_size[self.depth - d - 1] = self.hierarchy_structure[self.depth - d - 1][1] * self.hierarchy_size[self.depth - d]
			self.number_of_non_leaf_hierarchy_nodes += self.hierarchy_structure[self.depth - d - 1][1] * self.hierarchy_size[self.depth - d]

		# Represents hierarchy structure for transfer to GPU
		self.hierarchy_structure_factors = [0] * (self.depth - 1)
		self.hierarchy_structure_type = [0] * (self.depth - 1)
		for d in range(1, self.depth):
			self.hierarchy_structure_type[d-1] = self.hierarchy_structure[d][0]
			self.hierarchy_structure_factors[d-1] = self.hierarchy_structure[d][1]

		# Calculates total number of features spanned by the hierarchy
		self.number_of_features_hierarchy = 1
		for d in range(self.depth - 1, -1, -1):
			if (self.hierarchy_structure[d][0] == OR_GROUP or self.hierarchy_structure[d][0] == OR_GROUP_CONVOLUTION or self.hierarchy_structure[d][0] == AND_GROUP):
				self.number_of_features_hierarchy *= self.hierarchy_structure[d][1]

		# Calculates literal chunks per leaf
		self.number_of_features_per_leaf = self.hierarchy_structure[0][1]
		if self.append_negated:
			self.number_of_literals = self.number_of_features_hierarchy * 2
			self.number_of_literals_per_leaf = self.number_of_features_per_leaf * 2
			self.number_of_literal_chunks_per_leaf = int((self.number_of_literals_per_leaf - 1) / 32 + 1)
		else:
			self.number_of_literals = self.number_of_features_hierarchy
			self.number_of_literals_per_leaf = self.number_of_features_per_leaf
			self.number_of_literal_chunks_per_leaf = int((self.number_of_literals_per_leaf - 1) / 32 + 1)

		if self.literal_budget == None:
			self.literal_budget = self.number_of_literals_per_leaf

		# Calculates the number of literal chunks for the full hierarchy
		self.hierarchy_size[0] = self.number_of_literal_chunks_per_leaf * self.hierarchy_size[1]

		self.number_of_ta_teams = 1
		for d in range(self.depth - 1):
			if self.hierarchy_structure[d][0] != OR_GROUP_CONVOLUTION: # OR_GROUP_CONVOLUTION reuses the same TA
				self.number_of_ta_teams = self.hierarchy_structure[self.depth - d - 1][1] * self.number_of_ta_teams

		# Calculates number of literal chunks overall for the feature vector (ignores OR- and AND alternatives)
		self.number_of_literal_chunks = self.number_of_literal_chunks_per_leaf
		for d in range(self.depth - 1, 0, -1):
			if (self.hierarchy_structure[d][0] == OR_GROUP or self.hierarchy_structure[d][0] == OR_GROUP_CONVOLUTION or self.hierarchy_structure[d][0] == AND_GROUP): # OR_GROUP, OR_GROUP_CONVOLUTION, and AND_GROUP join the features of their children
				self.number_of_literal_chunks *= self.hierarchy_structure[d][1]

		self.np_rng = np.random.default_rng(seed)
		if seed is not None:
			self.cuda_rng = curandom.XORWOWRandomNumberGenerator(seed_getter=lambda N: gpuarray.to_gpu(self.np_rng.integers(1, 2**30, size=N).astype(np.int32)))
		else:
			self.cuda_rng = curandom.XORWOWRandomNumberGenerator() 

		self.cuda_modules()

		self.first = True
		self.ta_state_hierarchy = None

	def cuda_modules(self):
		parameters = """
	#define CLAUSES %d
	#define DEPTH %d
	#define COMPONENTS %d
	#define TA_TEAMS %d
	#define LITERALS_PER_LEAF %d
	#define TA_CHUNKS_PER_LEAF %d
	#define LITERAL_CHUNKS %d
	#define STATE_BITS %d
	#define BOOST_TRUE_POSITIVE_FEEDBACK %d
	#define S %f
	#define THRESHOLD %d
	#define LOCAL_UPDATE_P %d
	#define Q %f
	#define TYPE_IA_II_RATIO_CLAUSES %f
	#define TYPE_IA_II_RATIO_WEIGHTS %f
	#define CLAUSE_WEIGHT_UPDATE_RATIO %f
	#define LITERAL_BUDGET %d
	#define BINARY_INFERENCE %d
	#define CONSTANT_UPDATE_P %d
	#define AND_GROUP_NORMALIZATION %d
	#define CLIP_WEIGHTS %d

	#define AND_GROUP %d
	#define AND_ALTERNATIVES %d
	#define OR_GROUP %d
	#define OR_GROUP_CONVOLUTION %d
	#define OR_ALTERNATIVES %d

	#define NEGATIVE_CLAUSES %d
	#define FLIP_POLARITY %d
		""" % (self.number_of_clauses,
			self.depth,
			self.hierarchy_size[1],
			self.number_of_ta_teams,
			self.number_of_literals_per_leaf,
			self.number_of_literal_chunks_per_leaf,
			self.number_of_literal_chunks,
			self.number_of_state_bits,
			self.boost_true_positive_feedback,
			self.s,
			self.T,
			self.local_update_p,
			self.q,
			self.type_ia_ii_ratio_clauses,
			self.type_ia_ii_ratio_weights,
			self.clause_weight_update_ratio,
			self.literal_budget,
			self.binary_inference,
			self.constant_update_p,
			self.and_group_normalization,
			self.clip_weights,
			AND_GROUP,
			AND_ALTERNATIVES,
			OR_GROUP,
			OR_GROUP_CONVOLUTION,
			OR_ALTERNATIVES,
			self.negative_clauses,
			self.flip_polarity
		)

		mod_prepare = SourceModule(parameters + kernels.code_header + kernels.code_prepare, no_extern_c=True)
		self.prepare_weights = mod_prepare.get_function("prepare_weights")
		self.prepare_hierarchy = mod_prepare.get_function("prepare_hierarchy")

		source = parameters + kernels.code_header + kernels.code_update
		mod_update = SourceModule(source, no_extern_c=True)
		self.trainer = None
		device = cuda.Context.get_device()
		owners = self.number_of_clauses * self.hierarchy_size[1]
		# Independent leaves must retain their original RNG indices. Bound
		# per-thread state for both kernels, including multi-slot trees.
		slots = (owners + device.max_threads_per_block - 1) // device.max_threads_per_block
		flat = self.depth == 2 and self.hierarchy_size[1] == 1 and owners >= 32
		words = self.number_of_literal_chunks_per_leaf * self.number_of_state_bits
		if (isinstance(self, TsetlinMachine) and self.depth >= 2 and words * (1 if flat else slots) <= 1024
				and not self.and_group_normalization and self.clause_sweep_range == self.number_of_clauses
				and self.grid[1:] == self.block[1:] == (1, 1)
				and 0 < owners <= self.block[0] * self.grid[0] and not device.kernel_exec_timeout
				and self.number_of_ta_teams == self.hierarchy_size[1]
				and all(op in (AND_GROUP, OR_GROUP, AND_ALTERNATIVES, OR_ALTERNATIVES) and n > 0
					for op, n in self.hierarchy_structure[1:])):
			source += kernels.code_training
			try:
				if flat:
					self.trainer = _FlatTrainer(source + kernels.code_train_flat, owners)
				else:
					self.trainer = _TreeTrainer(source, self, owners, slots, device)
				if self.trainer and not self.trainer.capacity:
					self.trainer = None
			except (OSError, AttributeError, cuda.CompileError):
				pass  # Keep the original kernels if the fast path is unavailable.

		self.update_hierarchy = mod_update.get_function("update_hierarchy")
		self.update_hierarchy.prepare("PiPPPPiPPPPPii")

		self.update_weights = mod_update.get_function("update_weights")
		self.update_weights.prepare("PiiPPPPii")

		self.evaluate_leaves = mod_update.get_function("evaluate_leaves")
		self.evaluate_leaves.prepare("PPPiPPPi")

		self.max_clause_output = mod_update.get_function("max_clause_output")
		self.max_clause_output.prepare("iPP")

		self.evaluate_final = mod_update.get_function("evaluate_final")
		self.evaluate_final.prepare("iPPPi")

		self.rescale_final = mod_update.get_function("rescale_final")
		self.rescale_final.prepare("iPP")

		self.evaluate_and_groups = mod_update.get_function("evaluate_and_groups")
		self.evaluate_and_groups.prepare("PPii")

		self.propagate_and_group_false_truth_values = mod_update.get_function("propagate_and_group_false_truth_values")
		self.propagate_and_group_false_truth_values.prepare("PPii")

		self.propagate_or_group_false_truth_values_convolution = mod_update.get_function("propagate_or_group_false_truth_values_convolution")
		self.propagate_or_group_false_truth_values_convolution.prepare("PPPii")

		self.evaluate_or_groups = mod_update.get_function("evaluate_or_groups")
		self.evaluate_or_groups.prepare("PPii")

		self.evaluate_or_groups_convolution = mod_update.get_function("evaluate_or_groups_convolution")
		self.evaluate_or_groups_convolution.prepare("PPii")

		self.evaluate_or_alternatives = mod_update.get_function("evaluate_or_alternatives")
		self.evaluate_or_alternatives.prepare("PPii")

		# CUDA modules for encoding input data
		mod_encode = SourceModule(kernels.code_encode, no_extern_c=True)
		self.prepare_encode_hierarchy = mod_encode.get_function("prepare_encode_hierarchy")
		self.encode_hierarchy = mod_encode.get_function("encode_hierarchy")
		self.select_rows = mod_encode.get_function("select_rows")
		self.select_rows.prepare("PPPii")

		mod_clauses = SourceModule(parameters + kernels.code_clauses, no_extern_c=True)
		self.kernel_get_ta_states = mod_clauses.get_function("get_ta_states")

	def encode_X(self, X, encoded_X_hierarchy_gpu):
		number_of_examples = X.shape[0]

		# Allocates GPU memory for input data
		if isinstance(X, GPUArray):
			if X.dtype != np.uint32 or not X.flags.c_contiguous:
				raise ValueError("GPU input must be a contiguous uint32 array")
			X_gpu = X
		else:
			Xm = np.ascontiguousarray(X, dtype=np.uint32)
			X_gpu = cuda.mem_alloc(Xm.nbytes)
			cuda.memcpy_htod(X_gpu, Xm)

		# Prepares for leaf encoding of the input data
		self.prepare_encode_hierarchy(X_gpu, encoded_X_hierarchy_gpu, np.int32(self.number_of_literal_chunks), np.int32(number_of_examples), grid=self.grid, block=self.block)
		
		# Encodes the input data split across the leaves
		self.encode_hierarchy(X_gpu, encoded_X_hierarchy_gpu, np.int32(self.number_of_features_hierarchy), np.int32(self.number_of_literal_chunks), np.int32(self.hierarchy_size[1]), np.int32(self.number_of_features_per_leaf), np.int32(self.number_of_literal_chunks_per_leaf), np.int32(self.append_negated), np.int32(number_of_examples), grid=self.grid, block=self.block)

	def allocate_gpu_memory(self):
		# GPU memory for accumulating votes, level by level
		self.hierarchy_votes = []
		for d in range(1, self.depth):
			self.hierarchy_votes.append(cuda.mem_alloc(self.number_of_clauses*int(self.hierarchy_size[d])*4))
		self.hierarchy_votes.append(cuda.mem_alloc(self.number_of_clauses*4))
		if isinstance(self.trainer, _TreeTrainer):
			self.vote_ptrs = gpuarray.to_gpu(np.array([int(v) for v in self.hierarchy_votes], np.uint64))
		self.clause_output = np.empty(self.number_of_clauses, dtype=np.float32)

		# GPU memory for storing hierarchy structure
		self.hierarchy_structure_factors_gpu = cuda.mem_alloc((self.depth-1)*4)
		cuda.memcpy_htod(self.hierarchy_structure_factors_gpu, np.array(self.hierarchy_structure_factors, dtype=np.int32))

		# GPU memory for storing hierarchy structure
		self.hierarchy_structure_type_gpu = cuda.mem_alloc((self.depth-1)*4)
		cuda.memcpy_htod(self.hierarchy_structure_type_gpu, np.array(self.hierarchy_structure_type, dtype=np.int32))

		# GPU memory for storing Tsetlin Automata states
		self.ta_state_hierarchy_gpu = cuda.mem_alloc(self.number_of_clauses*self.number_of_ta_teams*self.number_of_literal_chunks_per_leaf*self.number_of_state_bits*4)
		self.clause_weights_gpu = cuda.mem_alloc(self.number_of_outputs*self.number_of_clauses*4)
		self.component_weights_gpu = cuda.mem_alloc(self.number_of_clauses*self.hierarchy_size[1]*4) # Only positive weights...
		self.class_sum_gpu = cuda.mem_alloc(self.number_of_outputs*4)
		self.class_sum = np.ascontiguousarray(np.empty(self.number_of_outputs)).astype(np.float32)

	def ta_action(self, clause, leaf, ta):
		if self.ta_state_hierarchy is None:
			self.ta_state_hierarchy = np.empty(self.number_of_clauses*self.number_of_ta_teams*self.number_of_literal_chunks_per_leaf*self.number_of_state_bits, dtype=np.uint32)
			cuda.memcpy_dtoh(self.ta_state_hierarchy, self.ta_state_hierarchy_gpu)
			self.ta_state_hierarchy = self.ta_state_hierarchy.reshape((self.number_of_clauses, self.number_of_ta_teams, self.number_of_literal_chunks_per_leaf, self.number_of_state_bits))

		return (self.ta_state_hierarchy[clause, leaf, ta // 32, self.number_of_state_bits-1] & (1 << (ta % 32))) > 0

	def ta_state(self, clause, leaf, ta):
		if self.ta_state_hierarchy is None:
			self.ta_state_hierarchy = np.empty(self.number_of_clauses*self.number_of_ta_teams*self.number_of_literal_chunks_per_leaf*self.number_of_state_bits, dtype=np.uint32)
			cuda.memcpy_dtoh(self.ta_state_hierarchy, self.ta_state_hierarchy_gpu)
			self.ta_state_hierarchy = self.ta_state_hierarchy.reshape((self.number_of_clauses, self.number_of_ta_teams, self.number_of_literal_chunks_per_leaf, self.number_of_state_bits))
		
		state = 0
		for b in range(self.number_of_state_bits):
			if (self.ta_state_hierarchy[clause, leaf, ta // 32, b] & (1 << (ta % 32))) > 0:
				state |= (1 << b)
		
		return state

	def get_clause_weight(self, clause):
		clause_weights = np.empty(self.number_of_outputs*self.number_of_clauses).astype(np.int32)
		cuda.memcpy_dtoh(clause_weights, self.clause_weights_gpu)
		return(clause_weights[clause])

	def get_state(self):
		# To be updated
		ta_state_hierarchy = np.empty(self.number_of_clauses*self.number_of_ta_teams*self.number_of_literal_chunks_per_leaf*self.number_of_state_bits, dtype=np.uint32)
		cuda.memcpy_dtoh(ta_state_hierarchy, self.ta_state_hierarchy_gpu)
		clause_weights = np.empty(self.number_of_outputs*self.number_of_clauses).astype(np.int32)
		cuda.memcpy_dtoh(self.clause_weights, self.clause_weights_gpu)
		return((ta_state_hierarchy, self.clause_weights, self.number_of_outputs, self.number_of_clauses, self.hierarchy_structure, self.boost_true_positive_feedback, self.number_of_state_bits, self.append_negated, self.min_y, self.max_y))

	def set_state(self, state):
		# To be updated
		self.number_of_outputs = state[2]
		self.number_of_clauses = state[3]
		self.hierarchy_structure = state[4]
		self.boost_true_positive_feedback = state[5]
		self.number_of_state_bits = state[6]
		self.append_negated = state[7]
		self.min_y = state[8]
		self.max_y = state[9]
		
		self.ta_state_hierarchy_gpu = cuda.mem_alloc(self.number_of_clauses*self.number_of_ta_teams*self.number_of_state_bits*4)
		self.clause_weights_gpu = cuda.mem_alloc(self.number_of_outputs*self.number_of_clauses*4)
		cuda.memcpy_htod(self.ta_state_hierarchy_gpu, state[0])
		cuda.memcpy_htod(self.clause_weights_gpu, state[1])

		self.ta_state_hierarchy = Non

	# Transform input data for processing at next layer
	def transform(self, X):
		number_of_examples = X.shape[0]
		
		encoded_X_hierarchy_test_gpu = cuda.mem_alloc(int(number_of_examples * self.number_of_literal_chunks * 4))
		self.encode_X(X, encoded_X_hierarchy_test_gpu)

		X_transformed = np.ascontiguousarray(np.empty((number_of_examples, self.number_of_clauses))).astype(np.float32)

		self.clause_sweep_range_distribution = np.zeros(self.number_of_clauses)
		for e in range(number_of_examples):
			self.evaluate_hierarchy(encoded_X_hierarchy_test_gpu, e)
			cuda.memcpy_dtoh(self.clause_output, self.hierarchy_votes[self.depth-1])
			X_transformed[e,:] = self.clause_output

		return X_transformed

	def initialize_weights_and_ta_states(self):
		self.prepare_weights(self.cuda_rng.state, np.int32(self.tm_type), np.int32(self.number_of_outputs), self.clause_weights_gpu, grid=self.grid, block=self.block)

		self.prepare_hierarchy(np.int32(self.number_of_outputs), self.ta_state_hierarchy_gpu, grid=self.grid, block=self.block)

	def evaluate_hierarchy(self, encoded_X_hierarchy, e):
		# Initializes class sums to zero
		cuda.memset_d32(self.class_sum_gpu, 0, self.number_of_outputs)

		# Evaluates all the hierarchy leaves in parallel
		self.evaluate_leaves.prepared_call(
			self.grid,
			self.block,
			self.ta_state_hierarchy_gpu,
			self.component_weights_gpu,
			self.hierarchy_votes[0],
			self.depth,
			self.hierarchy_structure_factors_gpu,
			self.hierarchy_structure_type_gpu,
			encoded_X_hierarchy,
			np.int32(e)
		)

		# Propagates votes bottom-up in the hierarchy, starting from the clause components (leaves)
		for d in range(1, self.depth):
			if (self.hierarchy_structure[d][0] == AND_GROUP or self.hierarchy_structure[d][0] == AND_ALTERNATIVES):
				self.evaluate_and_groups.prepared_call(
					self.grid,
					self.block,
					self.hierarchy_votes[d-1],
					self.hierarchy_votes[d],
					self.hierarchy_size[d + 1],
					self.hierarchy_structure[d][1]
				)
			elif self.hierarchy_structure[d][0] == OR_GROUP:
				self.evaluate_or_groups.prepared_call(
					self.grid,
					self.block,
					self.hierarchy_votes[d-1],
					self.hierarchy_votes[d],
					self.hierarchy_size[d + 1],
					self.hierarchy_structure[d][1]
				)
			elif self.hierarchy_structure[d][0] == OR_GROUP_CONVOLUTION:
				self.evaluate_or_groups_convolution.prepared_call(
					self.grid,
					self.block,
					self.hierarchy_votes[d-1],
					self.hierarchy_votes[d],
					self.hierarchy_size[d + 1],
					self.hierarchy_structure[d][1]
				)
			elif self.hierarchy_structure[d][0] == OR_ALTERNATIVES:
				self.evaluate_or_alternatives.prepared_call(
					self.grid,
					self.block,
					self.hierarchy_votes[d-1],
					self.hierarchy_votes[d],
					self.hierarchy_size[d + 1],
					self.hierarchy_structure[d][1]
				)
			else:
				raise ValueError("Unknown Node Type!")

		if self.clause_sweep_range == self.number_of_clauses:
			self.stop_clause = self.number_of_clauses
		else:
			cuda.memcpy_dtoh(self.clause_output, self.hierarchy_votes[self.depth-1])
			match_counter = 0
			for i in range(self.number_of_clauses):
				if self.clause_output[i] > 0:
					match_counter += 1
					if match_counter >= self.clause_sweep_range:
						break
			self.stop_clause = i + 1

		self.clause_sweep_range_distribution[self.stop_clause-1] += 1

		# Adds up the votes from each clause (hierarchy root)
		self.evaluate_final.prepared_call(
			self.grid,
			self.block,
			np.int32(self.number_of_outputs),
			self.hierarchy_votes[self.depth-1],
			self.clause_weights_gpu,
			self.class_sum_gpu,
			np.int32(self.stop_clause)
		)

	def _fit(self, X, encoded_Y, pending=None):
		if self.number_of_features_hierarchy != X.shape[1]:
			print("The number of features spanned by hierarchy does not align with the input data.")
			sys.exit(-1)

		number_of_examples = X.shape[0]

		if self.first:
			# Allocates memory and prepares weights and Tsetlin automata states on first run 
			self.allocate_gpu_memory()

			self.initialize_weights_and_ta_states()

			self.first = False
		
		# Allocates GPU memory for training data
		encoded_X_hierarchy_training_gpu = cuda.mem_alloc(int(number_of_examples * self.number_of_literal_chunks * 4))
		Y_gpu = cuda.mem_alloc(encoded_Y.nbytes)

		self.encode_X(X, encoded_X_hierarchy_training_gpu)
		cuda.memcpy_htod(Y_gpu, encoded_Y)

		self.clause_sweep_range_distribution = np.zeros(self.number_of_clauses)
		if self.trainer is not None and number_of_examples and self.clause_sweep_range == self.number_of_clauses:
			job = (self, encoded_X_hierarchy_training_gpu, Y_gpu, number_of_examples, cuda.mem_alloc(4))
			if pending is None:
				_train_group([job])
			else:
				pending.append(job)
		else:
			self._train_rows(encoded_X_hierarchy_training_gpu, Y_gpu, number_of_examples, 0)

	def _train_rows(self, encoded_X_hierarchy_training_gpu, Y_gpu, number_of_examples, start):
		for e in range(start, number_of_examples):
			self.evaluate_hierarchy(encoded_X_hierarchy_training_gpu, e)

			# Propagates the root value and any intermittent node values back to the leaves.
			# The purpose is to determine which leaves only has True nodes on the path from leaf to root.
			for d in range(self.depth-1, 0, -1):
				if self.hierarchy_structure[d][0] != OR_GROUP_CONVOLUTION:
					self.propagate_and_group_false_truth_values.prepared_call(
						self.grid,
						self.block,
						self.hierarchy_votes[d-1],
						self.hierarchy_votes[d],
						self.hierarchy_size[d + 1],
						self.hierarchy_structure[d][1]
					)
				else:
					self.propagate_or_group_false_truth_values_convolution.prepared_call(
						self.grid,
						self.block,
						self.cuda_rng.state,
						self.hierarchy_votes[d-1],
						self.hierarchy_votes[d],
						self.hierarchy_size[d + 1],
						self.hierarchy_structure[d][1]
					)

			# Updates the clause components (leaves) based on the propagated truth values
			self.update_hierarchy.prepared_call(
				self.grid,
				self.block,
				self.cuda_rng.state,
				np.int32(self.number_of_outputs),
				self.ta_state_hierarchy_gpu,
				self.hierarchy_votes[self.depth-1],
				self.clause_weights_gpu,
				self.hierarchy_votes[0],
				self.depth,
				self.hierarchy_structure_factors_gpu,
				self.hierarchy_structure_type_gpu,
				self.class_sum_gpu,
				encoded_X_hierarchy_training_gpu,
				Y_gpu,
				np.int32(e),
				np.int32(self.stop_clause)
			)

			# Updates the clause weights
			if (self.tm_type in [WEIGHTED_TM, COALESCED_TM]):
				self.update_weights.prepared_call(
					self.grid,
					self.block,
					self.cuda_rng.state,
					np.int32(self.tm_type),
					np.int32(self.number_of_outputs),
					self.clause_weights_gpu,
					self.hierarchy_votes[self.depth-1],
					self.class_sum_gpu,
					Y_gpu,
					np.int32(e),
					np.int32(self.stop_clause)
				)
		
		self.ta_state_hierarchy = None

		return
       
	def _score(self, X):
		number_of_examples = X.shape[0]
		
		encoded_X_hierarchy_test_gpu = cuda.mem_alloc(int(number_of_examples * self.number_of_literal_chunks * 4))
		self.encode_X(X, encoded_X_hierarchy_test_gpu)

		class_sum = np.ascontiguousarray(np.zeros((self.number_of_outputs, number_of_examples))).astype(np.float32)

		self.clause_sweep_range_distribution = np.zeros(self.number_of_clauses)
		for e in range(number_of_examples):
			self.evaluate_hierarchy(encoded_X_hierarchy_test_gpu, e)

			cuda.memcpy_dtoh(self.class_sum, self.class_sum_gpu)
			class_sum[:, e] = self.class_sum
	
		if self.no_clipping:
			class_sum = class_sum.reshape((self.number_of_outputs, number_of_examples))
		else:
			class_sum = np.clip(class_sum.reshape((self.number_of_outputs, number_of_examples)), -self.T, self.T)

		return class_sum

	def get_ta_states(self) -> np.ndarray:
		"""
		Get state value for each TA.
		Returns: Numpy array of shape (number_of_clauses, number_of_clause_components, number_of_literals_per_leaf)
		"""
		# Mem Allocation
		ta_states_gpu = gpuarray.to_gpu(
			np.zeros((self.number_of_clauses, self.hierarchy_size[1], self.number_of_literals_per_leaf), dtype=np.uint32)
		)

		# Calculate grid size based on the kernel
		total = self.number_of_clauses * self.hierarchy_size[1] * self.number_of_literals_per_leaf
		grid = (((total + self.block[0] - 1) // self.block[0]), 1, 1)
		self.kernel_get_ta_states(self.ta_state_hierarchy_gpu, ta_states_gpu, block=self.block, grid=grid)

		# Copy back to CPU
		return ta_states_gpu.get()

	def get_literals(self):
		"""
		Get included literals for each clause.
		Returns: Numpy array of shape (number_of_clauses, number_of_clause_components, number_of_literals_per_leaf)
		"""
		return (self.get_ta_states() >= (1 << (self.number_of_state_bits - 1))).astype(np.uint8)

	def map_ta_id_to_feature_id(self):
		"""
		Return an array of shape(number_of_clause_components, number_of_literals_per_leaf). That is the total number of TAs in a clause. Maps each TA id to a feature_id in the input. In each component, the first half of the TAs correspond to the positive features, and the second half correspond to the negated features.
		"""
		# BFS top-down traversal
		q = deque()
		q.append((self.depth - 1, 0, 0)) # (level, node_id, group_id)

		comp_grps = -1 * np.ones(self.hierarchy_size[1], dtype=np.int32)
		while q:
			level, node_id, group_id = q.popleft()

			if level == 0:
				# This is the leaf component
				comp_grps[node_id] = group_id
				continue

			n_children = self.hierarchy_structure[level][1]
			is_alt = self.hierarchy_structure[level][0] in (OR_ALTERNATIVES, AND_ALTERNATIVES)
			for child_pos in range(n_children):
				child_id = node_id * n_children + child_pos
				if is_alt:
					# All children share the same features
					child_group_id = group_id
				else:
					# Features are partitioned among the children
					child_group_id = group_id * n_children + child_pos

				q.append((level - 1, child_id, child_group_id))

		# map each TA in a component to a feature
		half = self.number_of_literals_per_leaf // 2
		lit_ids = np.arange(self.number_of_literals_per_leaf)
		local_feats = lit_ids % half if self.append_negated else lit_ids
		fmap = comp_grps[:, None] * (half if self.append_negated else self.number_of_literals_per_leaf) + local_feats[None, :]

		return fmap

	def calc_hierarchy_votes(self, X):
		"""
		Get the clause activation information for each sample in X.
		"""
		assert not self.first, "Model must be trained before getting activations."

		number_of_examples = X.shape[0]
		encoded_X_hierarchy_test_gpu = gpuarray.empty((number_of_examples, self.number_of_literal_chunks), dtype=np.uint32)
		self.encode_X(X, encoded_X_hierarchy_test_gpu.gpudata)

		class_sum = np.zeros((self.number_of_outputs, number_of_examples), dtype=np.float32)
		class_sum_example = np.zeros(self.number_of_outputs, dtype=np.float32)
		hierarchy_votes = []
		for e in range(number_of_examples):
			self.evaluate_hierarchy(encoded_X_hierarchy_test_gpu.gpudata, e)

			cuda.memcpy_dtoh(class_sum_example, self.class_sum_gpu)
			class_sum[:, e] = class_sum_example

			hierarchy_votes_example = []
			for d in range(self.depth):
				temp_arr = np.zeros(self.number_of_clauses*int(self.hierarchy_size[d+1]), dtype=np.float32)
				cuda.memcpy_dtoh(temp_arr, self.hierarchy_votes[d])
				hierarchy_votes_example.append(temp_arr.reshape((self.number_of_clauses, int(self.hierarchy_size[d+1]))))

			hierarchy_votes.append(hierarchy_votes_example)
		
		class_sum = np.clip(class_sum.reshape((self.number_of_outputs, number_of_examples)), -self.T, self.T)
		return hierarchy_votes, class_sum

	def print_hierarchy(self, add_ta_state=False, precision_recall=None):
		for i in range(self.number_of_clauses):
			if precision_recall != None:
				print("\nCLAUSE #%d (W:%d P:%.1f%% R:%.1f%%): " % (i, self.get_clause_weight(i), 100.0*precision_recall[0][i], 100.0*precision_recall[1][i]), end='')
			else:
				print("\nCLAUSE #%d (W:%d): " % (i, self.get_clause_weight(i)), end='')

			previous_index = np.ones((self.depth-1), dtype=np.int32)*-1
			for j in range(self.hierarchy_size[1]):
				component_remainder = j
				size = 1

				left = []
				right = []
				inside = []
				feature_base = 0
				size = self.hierarchy_structure[0][1]
				for d in range(1, self.depth):
					depth_d_node_index = component_remainder % self.hierarchy_structure[d][1]
					component_remainder = component_remainder // self.hierarchy_structure[d][1]

					if (self.hierarchy_structure[d][0] != OR_ALTERNATIVES) and (self.hierarchy_structure[d][0] != AND_ALTERNATIVES):
						feature_base += size * depth_d_node_index 
						size *= self.hierarchy_structure[d][1];

					if previous_index[d-1] == -1:
						left.append("(")
					elif depth_d_node_index == 0 and previous_index[d-1] != depth_d_node_index:
						right.append(")")
						left.insert(0, "(")
					elif previous_index[d-1] != depth_d_node_index:
						if self.hierarchy_structure[d][0] in [AND_GROUP, AND_ALTERNATIVES]:
							inside.append(" AND ")
						elif self.hierarchy_structure[d][0] in [OR_GROUP, OR_GROUP_CONVOLUTION, OR_ALTERNATIVES]:
							inside.append(" OR ")
					
					previous_index[d-1] = depth_d_node_index

				for s in right:
					print(s, end='')

				for s in inside:
					print(s, end='')

				for s in left:
					print(s, end='')

				l = []
				for k in range(self.number_of_literals_per_leaf):
					if self.ta_action(i, j, k):
						if (not self.append_negated) or k < self.number_of_literals_per_leaf // 2:
							if add_ta_state:
								l.append("x%d[%d]" % (feature_base + k, self.ta_state(i, j, k)))
							else:
								l.append("x%d" % (feature_base + k,))
						else:
							if add_ta_state:
								l.append("NOT x%d[%d]" % (feature_base + k - self.number_of_literals_per_leaf // 2, self.ta_state(i, j, k)))
							else:
								l.append("NOT x%d" % (feature_base + k - self.number_of_literals_per_leaf // 2,))
				
				if len(l) > 1:
					print("(" + " AND ".join(l) + ")", end = '')
				elif len(l) == 1:
					print(l[0], end = '')

			print(")" * (self.depth - 1))

	def write_hierarchy_to_file(self, f, add_ta_state=False, precision_recall=None):
		for i in range(self.number_of_clauses):
			if precision_recall != None:
				f.write("\nCLAUSE #%d (W:%d P:%.1f%% R:%.1f%%): " % (i, self.get_clause_weight(i), 100.0*precision_recall[0][i], 100.0*precision_recall[1][i]))
			else:
				f.write("\nCLAUSE #%d (W:%d): " % (i, self.get_clause_weight(i)))

			previous_index = np.ones((self.depth-1), dtype=np.int32)*-1
			for j in range(self.hierarchy_size[1]):
				component_remainder = j
				size = 1

				left = []
				right = []
				inside = []
				feature_base = 0
				size = self.hierarchy_structure[0][1]
				for d in range(1, self.depth):
					depth_d_node_index = component_remainder % self.hierarchy_structure[d][1]
					component_remainder = component_remainder // self.hierarchy_structure[d][1]

					if (self.hierarchy_structure[d][0] != OR_ALTERNATIVES) and (self.hierarchy_structure[d][0] != AND_ALTERNATIVES):
						feature_base += size * depth_d_node_index 
						size *= self.hierarchy_structure[d][1];

					if previous_index[d-1] == -1:
						left.append("(")
					elif depth_d_node_index == 0 and previous_index[d-1] != depth_d_node_index:
						right.append(")")
						left.insert(0, "(")
					elif previous_index[d-1] != depth_d_node_index:
						if self.hierarchy_structure[d][0] in [AND_GROUP, AND_ALTERNATIVES]:
							inside.append(" AND ")
						elif self.hierarchy_structure[d][0] in [OR_GROUP, OR_GROUP_CONVOLUTION, OR_ALTERNATIVES]:
							inside.append(" OR ")
					
					previous_index[d-1] = depth_d_node_index

				for s in right:
					f.write(s)

				for s in inside:
					f.write(s)

				for s in left:
					f.write(s)

				l = []
				for k in range(self.number_of_literals_per_leaf):
					if self.ta_action(i, j, k):
						if (not self.append_negated) or k < self.number_of_literals_per_leaf // 2:
							if add_ta_state:
								l.append("x%d[%d]" % (feature_base + k, self.ta_state(i, j, k)))
							else:
								l.append("x%d" % (feature_base + k,))
						else:
							if add_ta_state:
								l.append("NOT x%d[%d]" % (feature_base + k - self.number_of_literals_per_leaf // 2, self.ta_state(i, j, k)))
							else:
								l.append("NOT x%d" % (feature_base + k - self.number_of_literals_per_leaf // 2,))
				
				if len(l) > 1:
					f.write("(" + " AND ".join(l) + ")")
				elif len(l) == 1:
					f.write(l[0])

			f.write(")" * (self.depth - 1))
			f.write("\n")

	def save(self) -> dict:
		ta_state_hierarchy = np.empty(self.number_of_clauses*self.hierarchy_size[0]*self.number_of_state_bits, dtype=np.uint32)
		cuda.memcpy_dtoh(ta_state_hierarchy, self.ta_state_hierarchy_gpu)

		clause_weights = np.empty(self.number_of_outputs*self.number_of_clauses, dtype=np.int32)
		cuda.memcpy_dtoh(clause_weights, self.clause_weights_gpu)

		return {
			'ta_state_hierarchy': ta_state_hierarchy,
			'clause_weights': clause_weights,
			'number_of_outputs': self.number_of_outputs,
			'min_y': self.min_y,
			'max_y': self.max_y,
			'params': {
				'number_of_clauses': self.number_of_clauses,
				'T': self.T,
				's': self.s,
				'q': self.q,
				'hierarchy_structure': self.hierarchy_structure,
				'boost_true_positive_feedback': self.boost_true_positive_feedback,
				'number_of_state_bits': self.number_of_state_bits,
				'append_negated': self.append_negated,
			},
			'negative_clauses': self.negative_clauses,
			'tm_type': self.tm_type,
			'flip_polarity': self.flip_polarity,
			'weighted_clauses': getattr(self, 'weighted_clauses', None),
		}

	def load(self, state_dict: dict):
		self.number_of_outputs = state_dict['number_of_outputs']
		self.min_y = state_dict['min_y']
		self.max_y = state_dict['max_y']

		self.allocate_gpu_memory()

		cuda.memcpy_htod(self.ta_state_hierarchy_gpu, state_dict['ta_state_hierarchy'])
		cuda.memcpy_htod(self.clause_weights_gpu, state_dict['clause_weights'])

		self.first = False
		self.ta_state_hierarchy = None

	
class MultiOutputTsetlinMachine(CommonTsetlinMachine):
	def __init__(
			self,
			number_of_clauses,
			T,
			s,
			clause_sweep_range=None,
			local_update_p=False,
			q=1.0,
			type_ia_ii_ratio_clauses=1.0,
			type_ia_ii_ratio_weights=1.0,
			clause_weight_update_ratio=1.0,
			literal_budget=None,
			no_clipping=False,
			constant_update_p=0,
			binary_inference=False,
			and_group_normalization=False,
			boost_true_positive_feedback=1,
			number_of_state_bits=8,
			append_negated=True,
			grid=(16*13,1,1),
			block=(128,1,1),
			seed=None
			):
		
		self.negative_clauses = 1
		super().__init__(
			number_of_clauses,
			T,
			s,
			clause_sweep_range=clause_sweep_range,
			local_update_p=local_update_p,
			q=q,
			type_ia_ii_ratio_clauses=type_ia_ii_ratio_clauses,
			type_ia_ii_ratio_weights=type_ia_ii_ratio_weights,
			clause_weight_update_ratio=clause_weight_update_ratio,
			literal_budget=literal_budget,
			no_clipping=no_clipping,
			constant_update_p=constant_update_p,
			binary_inference=binary_inference,
			and_group_normalization=and_group_normalization,
			boost_true_positive_feedback=boost_true_positive_feedback,
			number_of_state_bits=number_of_state_bits,
			append_negated=append_negated,
			grid=grid,
			block=block,
			seed=seed
			)

	def fit(self, X, Y):
		X = X.reshape(X.shape[0], X.shape[1], 1)

		self.number_of_outputs = Y.shape[1]
		self.patch_dim = (X.shape[1], 1, 1)

		self.max_y = None
		self.min_y = None
		
		encoded_Y = np.where(Y == 1, self.T, -self.T).astype(np.int32)
		self._fit(X, encoded_Y)

		return

	def score(self, X):
		X = X.reshape(X.shape[0], X.shape[1], 1)
		return self._score(X)

	def predict(self, X):
		return (self.score(X) >= 0).astype(np.uint32).transpose()

class MultiClassCoalescedTsetlinMachine(CommonTsetlinMachine):
	def __init__(
		self, number_of_clauses,
		T,
		s,
		clause_sweep_range=None,
		local_update_p=False,
		q=1.0,
		type_ia_ii_ratio_clauses=1.0,
		type_ia_ii_ratio_weights=1.0,
		clause_weight_update_ratio=1.0,
		literal_budget=None,
		no_clipping=False,
		constant_update_p=0,
		binary_inference=False,
		and_group_normalization=False,
		hierarchy_structure=((AND_GROUP, 1)),
		boost_true_positive_feedback=1,
		number_of_state_bits=8,
		append_negated=True,
		grid=(16*13,1,1),
		block=(128,1,1),
		seed=None
	):
		self.negative_clauses = 1
		self.tm_type = COALESCED_TM
		self.flip_polarity = 1

		super().__init__(
			number_of_clauses,
			T,
			s,
			clause_sweep_range=clause_sweep_range,
			local_update_p=local_update_p,
			q=q,
			type_ia_ii_ratio_clauses=type_ia_ii_ratio_clauses,
			type_ia_ii_ratio_weights=type_ia_ii_ratio_weights,
			clause_weight_update_ratio=clause_weight_update_ratio,
			literal_budget=literal_budget,
			no_clipping=no_clipping,
			constant_update_p=constant_update_p,
			binary_inference=binary_inference,
			and_group_normalization=and_group_normalization,
			hierarchy_structure=hierarchy_structure,
			boost_true_positive_feedback=boost_true_positive_feedback,
			number_of_state_bits=number_of_state_bits,
			append_negated=append_negated,
			grid=grid,
			block=block,
			seed=seed
			)

	def fit(self, X, Y):
		X = X.reshape(X.shape[0], X.shape[1], 1)

		self.number_of_outputs = int(np.max(Y) + 1)
		self.patch_dim = (X.shape[1], 1, 1)

		self.max_y = None
		self.min_y = None
		
		encoded_Y = np.empty((Y.shape[0], self.number_of_outputs), dtype = np.int32)
		for i in range(self.number_of_outputs):
			encoded_Y[:,i] = np.where(Y == i, self.T, -self.T)

		self._fit(X, encoded_Y)

		return

	def score(self, X):
		X = X.reshape(X.shape[0], X.shape[1], 1)
		return self._score(X)

	def predict(self, X):
		return np.argmax(self.score(X), axis=0)

class MultiClassTsetlinMachine:
	def __init__(
			self,
			number_of_clauses,
			T,
			s,
			clause_sweep_range=None,
			local_update_p=False,
			q=1.0,
			type_ia_ii_ratio_clauses=1.0,
			type_ia_ii_ratio_weights=1.0,
			clause_weight_update_ratio=1.0,
			literal_budget=None,
			no_clipping=False,
			constant_update_p=0,
			binary_inference=False,
			and_group_normalization=False,
			weighted_clauses=False,
			hierarchy_structure=((AND_GROUP, 1)),
			boost_true_positive_feedback=1,
			number_of_state_bits=8,
			append_negated=True,
			grid=(16*13,1,1),
			block=(128,1,1),
			seed=None
			):

		self.number_of_clauses = number_of_clauses
		self.T = T
		self.s = s
		self.clause_sweep_range = clause_sweep_range
		self.local_update_p = local_update_p
		self.q = q
		self.type_ia_ii_ratio_clauses=type_ia_ii_ratio_clauses
		self.type_ia_ii_ratio_weights=type_ia_ii_ratio_weights
		self.clause_weight_update_ratio=clause_weight_update_ratio
		self.literal_budget = literal_budget
		self.no_clipping = no_clipping
		self.constant_update_p = constant_update_p
		self.binary_inference = binary_inference
		self.and_group_normalization = and_group_normalization
		self.weighted_clauses = weighted_clauses
		self.hierarchy_structure = hierarchy_structure
		self.boost_true_positive_feedback = boost_true_positive_feedback
		self.number_of_state_bits = number_of_state_bits
		self.append_negated = append_negated
		self.grid = grid
		self.block = block
		self.seed = np.random.randint(1, 2**30) if seed is None else seed

		self.configured = False

	def fit(self, X, Y):
		"""Accept a uint32 GPUArray to reuse resident images across fits."""
		if isinstance(X, GPUArray):
			if X.dtype != np.uint32 or not X.flags.c_contiguous:
				raise ValueError("GPU input must be a contiguous uint32 array")
			if X.ndim != 2 or Y.ndim != 1 or X.shape[0] != Y.shape[0]:
				raise ValueError("GPU input must have shape (samples, features) and match Y")

		self.number_of_outputs = int(np.max(Y) + 1)

		if not self.configured:
			self.tms = []
			for i in range(self.number_of_outputs):
				self.tms.append(TsetlinMachine(
					self.number_of_clauses,
					self.T,
					self.s,
					clause_sweep_range=self.clause_sweep_range,
					local_update_p=self.local_update_p,
					q=self.q,
					type_ia_ii_ratio_clauses=self.type_ia_ii_ratio_clauses,
					type_ia_ii_ratio_weights=self.type_ia_ii_ratio_weights,
					clause_weight_update_ratio=self.clause_weight_update_ratio,
					literal_budget=self.literal_budget,
					no_clipping=self.no_clipping,
					constant_update_p=self.constant_update_p,
					binary_inference=self.binary_inference,
					and_group_normalization=self.and_group_normalization,
					weighted_clauses=self.weighted_clauses,
					hierarchy_structure=self.hierarchy_structure,
					boost_true_positive_feedback=self.boost_true_positive_feedback,
					number_of_state_bits=self.number_of_state_bits,
					append_negated=self.append_negated,
					grid=self.grid,
					block=self.block,
					seed=self.seed+i
					))

			self.configured = True

		pending = []
		headroom = 0
		for i in range(self.number_of_outputs):
			target_index = np.flatnonzero(Y == i)
			not_target_index = np.flatnonzero(Y != i)
			selected = np.random.rand(not_target_index.size) <= 1.0/(self.number_of_outputs - 1)

			balanced_index = np.hstack((target_index, not_target_index[selected]))
			balanced_Y = np.hstack((np.ones(target_index.size), np.zeros(np.count_nonzero(selected))))
			index = np.arange(balanced_index.size)
			np.random.shuffle(index)

			tm = self.tms[i]
			if tm.trainer is not None:
				# Reserve the next gather, encoded data, labels and initial model state.
				words = balanced_index.size * (X.shape[1] + tm.number_of_literal_chunks + 3)
				if tm.first:
					state = tm.number_of_ta_teams * tm.number_of_literal_chunks_per_leaf * tm.number_of_state_bits
					words += tm.number_of_clauses * (state + sum(tm.hierarchy_size[1:]) + tm.hierarchy_size[1] + 1)
				free = cuda.mem_get_info()[0]
				if pending and (4 * words + headroom > free or len(pending) >= tm.trainer.capacity):
					_train_group(pending)
					free = cuda.mem_get_info()[0]

			if isinstance(X, GPUArray):
				rows = gpuarray.to_gpu(balanced_index[index].astype(np.uint64))
				selected_X = gpuarray.empty((balanced_index.size, X.shape[1]), dtype=np.uint32)
				tm.select_rows.prepared_call((self.grid[0], 1, 1), (self.block[0], 1, 1),
					X.gpudata, rows.gpudata, selected_X.gpudata, np.int32(X.shape[1]), np.int32(balanced_index.size))
			else:
				selected_X = X[balanced_index[index]]
			tm._fit_binary(selected_X, balanced_Y[index], pending)
			if tm.trainer is not None:
				headroom = max(headroom, free - cuda.mem_get_info()[0] - 4 * words)
			del selected_X
			if isinstance(X, GPUArray):
				del rows
		if pending:
			_train_group(pending)
		return

	def score(self, X):
		class_sums = np.empty((self.number_of_outputs, X.shape[0]), dtype=np.float32)
		for i in range(self.number_of_outputs):
			class_sums[i,:] = self.tms[i].score(X)

		return class_sums

	def predict(self, X):
		return np.argmax(self.score(X), axis=0)

	def save(self) -> dict:
		return {
			'number_of_outputs': self.number_of_outputs,
			'tms': [t.save() for t in self.tms],
			'params': {
				'number_of_clauses': self.number_of_clauses,
				'T': self.T,
				's': self.s,
				'q': self.q,
				'weighted_clauses': self.weighted_clauses,
				'hierarchy_structure': self.hierarchy_structure,
				'boost_true_positive_feedback': self.boost_true_positive_feedback,
				'number_of_state_bits': self.number_of_state_bits,
				'append_negated': self.append_negated,
				'grid': self.grid,
				'block': self.block,
			},
		}

	def print_hierarchy(self, print_ta_state=False):
		for i in range(self.number_of_outputs):
			print("\nCLASS %d\n" % (i,))
			self.tms[i].print_hierarchy(print_ta_state = print_ta_state)

	def load(self, state_dict: dict):
		# To be updated
		self.number_of_outputs = state_dict['number_of_outputs']

		self.tms = []
		for tm_state in state_dict['tms']:
			t = TsetlinMachine(self.number_of_clauses, self.T, self.s, weighted_clauses=self.weighted_clauses, hierarchy_structure=self.hierarchy_structure, q=self.q, boost_true_positive_feedback=self.boost_true_positive_feedback, number_of_state_bits=self.number_of_state_bits, append_negated=self.append_negated, grid=self.grid, block=self.block)
			t.load(tm_state)
			self.tms.append(t)

		self.configured = True

class TsetlinMachine(CommonTsetlinMachine):
	def __init__(
			self,
			number_of_clauses,
			T,
			s,
			clause_sweep_range=None,
			local_update_p=False,
			q=1.0,
			type_ia_ii_ratio_clauses=1.0,
			type_ia_ii_ratio_weights=1.0,
			clause_weight_update_ratio=1.0,
			literal_budget=None,
			no_clipping=False,
			constant_update_p=0,
			binary_inference=False,
			and_group_normalization=False,
			weighted_clauses=False,
			hierarchy_structure=((AND_GROUP, 1)),
			boost_true_positive_feedback=1,
			number_of_state_bits=8,
			append_negated=True,
			grid=(16*13,1,1),
			block=(128,1,1),
			seed=None
			):

		self.negative_clauses = 1
		self.flip_polarity = 0

		if weighted_clauses:
			self.tm_type = WEIGHTED_TM
		else:
			self.tm_type = VANILLA_TM

		super().__init__(
			number_of_clauses,
			T,
			s,
			clause_sweep_range=clause_sweep_range,
			local_update_p=local_update_p,
			q=q,
			type_ia_ii_ratio_clauses=type_ia_ii_ratio_clauses,
			type_ia_ii_ratio_weights=type_ia_ii_ratio_weights,
			clause_weight_update_ratio=clause_weight_update_ratio,
			literal_budget=literal_budget,
			no_clipping=no_clipping,
			constant_update_p=constant_update_p,
			binary_inference=binary_inference,
			and_group_normalization=and_group_normalization,
			hierarchy_structure=hierarchy_structure,
			boost_true_positive_feedback=boost_true_positive_feedback,
			number_of_state_bits=number_of_state_bits,
			append_negated=append_negated,
			grid=grid,
			block=block,
			seed=seed
			)

	def fit(self, X, Y):
		self._fit_binary(X, Y, None)

	def _fit_binary(self, X, Y, pending):
		X = X.reshape(X.shape[0], X.shape[1], 1)

		self.number_of_outputs = 1

		self.max_y = None
		self.min_y = None
		
		encoded_Y = np.where(Y == 1, self.T, -self.T).astype(np.int32)

		self._fit(X, encoded_Y, pending)

		return

	def clause_precision(self, X, Y):
		X_transformed = self.transform(X)

		clause_precision = np.empty(self.number_of_clauses)
		for i in range(self.number_of_clauses):
			target_rows = (X_transformed[:,:i].sum(axis=1) <= (self.clause_sweep_range - 1))
			if (X_transformed[target_rows][:,i] > 0).sum() > 0:
				if self.get_clause_weight(i) >= 0:
					clause_precision[i] = Y[target_rows][X_transformed[target_rows][:,i] > 0].sum() / (X_transformed[target_rows][:,i] > 0).sum()
				else:
					clause_precision[i] = (1 - Y[target_rows][X_transformed[target_rows][:,i] > 0]).sum() / (X_transformed[target_rows][:,i] > 0).sum()
			else:
				clause_precision[i] = 0
				
		return clause_precision

	def clause_recall(self, X, Y):
		X_transformed = self.transform(X)

		clause_recall = np.empty(self.number_of_clauses)
		for i in range(self.number_of_clauses):
			target_rows = (X_transformed[:,:i].sum(axis=1) <= (self.clause_sweep_range - 1))
			if self.get_clause_weight(i) >= 0:
				if Y[target_rows].sum() > 0:
					clause_recall[i] = Y[target_rows][X_transformed[target_rows][:,i] > 0].sum() / Y[target_rows].sum()
				else:
					clause_recall[i] = 0.0
			else:
				if (1 - Y[target_rows]).sum() > 0:
					clause_recall[i] = (1 - Y[target_rows][X_transformed[target_rows][:,i] > 0]).sum() / (1 - Y[target_rows]).sum()
				else:
					clause_recall[i] = 0.0

		return clause_recall

	def score(self, X):
		X = X.reshape(X.shape[0], X.shape[1], 1)
		return self._score(X)[0,:]

	def predict(self, X):
		return (self.score(X) >= 0).astype(np.int32)

class TsetlinMachineChain:
	def __init__(
			self,
			number_of_tsetlin_machines,
			number_of_clauses,
			T,
			s,
			confidence_threshold = 0,
			chain_aggregation = "add",
			clause_sweep_range=None,
			local_update_p=False,
			q=1.0,
			type_ia_ii_ratio_clauses=1.0,
			type_ia_ii_ratio_weights=1.0,
			clause_weight_update_ratio=1.0,
			literal_budget=None,
			no_clipping=False,
			constant_update_p=False,
			binary_inference=False,
			and_group_normalization=False,
			weighted_clauses=False,
			hierarchy_structure=((AND_GROUP, 1)),
			boost_true_positive_feedback=True,
			number_of_state_bits=8,
			append_negated=True,
			grid=(16*13,1,1),
			block=(128,1,1),
			seed=None
			):

		self.number_of_tsetlin_machines = number_of_tsetlin_machines
		self.number_of_clauses = number_of_clauses
		self.T = T
		self.s = s
		self.confidence_threshold = confidence_threshold
		self.chain_aggregation = chain_aggregation
		if chain_aggregation not in ("replace", "add"):
			raise ValueError("chain_aggregation must be 'replace' or 'add'")
		self.clause_sweep_range=clause_sweep_range
		self.local_update_p=local_update_p
		self.q = q
		self.type_ia_ii_ratio_clauses=type_ia_ii_ratio_clauses
		self.type_ia_ii_ratio_weights=type_ia_ii_ratio_weights
		self.clause_weight_update_ratio=clause_weight_update_ratio
		self.literal_budget = literal_budget
		self.no_clipping = no_clipping
		self.constant_update_p = constant_update_p
		self.binary_inference = binary_inference
		self.and_group_normalization = and_group_normalization
		self.weighted_clauses = weighted_clauses
		self.hierarchy_structure = hierarchy_structure
		self.boost_true_positive_feedback = boost_true_positive_feedback
		self.number_of_state_bits = number_of_state_bits
		self.append_negated = append_negated
		self.grid = grid
		self.block = block
		self.seed = np.random.randint(1, 2**30) if seed is None else seed

		self.configured = False

	def fit(self, X, Y):
		if not self.configured:
			self.tms = []
			for i in range(self.number_of_tsetlin_machines):
				self.tms.append(TsetlinMachine(
					self.number_of_clauses,
					self.T,
					self.s,
					clause_sweep_range=self.clause_sweep_range,
					local_update_p=self.local_update_p,
					q=self.q,
					type_ia_ii_ratio_clauses=self.type_ia_ii_ratio_clauses,
					type_ia_ii_ratio_weights=self.type_ia_ii_ratio_weights,
					clause_weight_update_ratio=self.clause_weight_update_ratio,
					literal_budget=self.literal_budget,
					no_clipping=self.no_clipping,
					constant_update_p=self.constant_update_p,
					binary_inference=self.binary_inference,
					and_group_normalization=self.and_group_normalization,
					weighted_clauses=self.weighted_clauses,
					hierarchy_structure=self.hierarchy_structure,
					boost_true_positive_feedback=self.boost_true_positive_feedback,
					number_of_state_bits=self.number_of_state_bits,
					append_negated=self.append_negated,
					grid=self.grid,
					block=self.block,
					seed=self.seed+i
				))

			self.configured = True

		class_sums = np.zeros(X.shape[0], dtype=np.float32)
		for i in range(self.number_of_tsetlin_machines):
			mask = (np.abs(class_sums) <= self.confidence_threshold)

			if not mask.any():
				break
			
			self.tms[i].fit(X[mask], Y[mask])

			if self.chain_aggregation == "replace":
				class_sums[mask] = self.tms[i].score(X[mask])
			elif self.chain_aggregation == "add":
				class_sums[mask] += self.tms[i].score(X[mask])
		return

	def score(self, X):
		class_sums = np.zeros(X.shape[0], dtype=np.float32)
		for i in range(self.number_of_tsetlin_machines):
			mask = (np.abs(class_sums) <= self.confidence_threshold)
			if not mask.any() or self.tms[i].first:
				break

			if self.chain_aggregation == "replace":
				class_sums[mask] = self.tms[i].score(X[mask])
			elif self.chain_aggregation == "add":
				class_sums[mask] += self.tms[i].score(X[mask])

		return class_sums

	def predict(self, X):
		return (self.score(X) >= 0).astype(np.int32)

	def save(self) -> dict:
		return {
			'number_of_outputs': self.number_of_outputs,
			'tms': [t.save() for t in self.tms],
			'params': {
				'number_of_clauses': self.number_of_clauses,
				'T': self.T,
				's': self.s,
				'q': self.q,
				'weighted_clauses': self.weighted_clauses,
				'hierarchy_structure': self.hierarchy_structure,
				'boost_true_positive_feedback': self.boost_true_positive_feedback,
				'number_of_state_bits': self.number_of_state_bits,
				'append_negated': self.append_negated,
				'grid': self.grid,
				'block': self.block,
			},
		}

	def print_hierarchy(self, print_ta_state=False):
		for i in range(self.number_of_outputs):
			print("\nCLASS %d\n" % (i,))
			self.tms[i].print_hierarchy(print_ta_state = print_ta_state)

	def load(self, state_dict: dict):
		self.number_of_outputs = state_dict['number_of_outputs']

		self.tms = []
		for tm_state in state_dict['tms']:
			t = TsetlinMachine(self.number_of_clauses, self.T, self.s, weighted_clauses=self.weighted_clauses, hierarchy_structure=self.hierarchy_structure, q=self.q, boost_true_positive_feedback=self.boost_true_positive_feedback, number_of_state_bits=self.number_of_state_bits, append_negated=self.append_negated, grid=self.grid, block=self.block)
			t.load(tm_state)
			self.tms.append(t)

		self.configured = True

class RegressionTsetlinMachine(CommonTsetlinMachine):
	def __init__(
			self,
			number_of_clauses,
			T,
			s,
			clause_sweep_range=None,
			local_update_p=False,
			q=1.0,
			type_ia_ii_ratio_clauses=1.0,
			type_ia_ii_ratio_weights=1.0,
			clause_weight_update_ratio=1.0,
			literal_budget=None,
			and_group_normalization=False,
			hierarchy_structure=((AND_GROUP, 1)),
			boost_true_positive_feedback=1,
			number_of_state_bits=8,
			append_negated=True,
			grid=(16*13,1,1),
			block=(128,1,1),
			seed=None
			):

		self.negative_clauses = 0
		self.flip_polarity = 0

		super().__init__(
			number_of_clauses,
			T,
			s,
			clause_sweep_range=clause_sweep_range,
			local_update_p=local_update_p,
			q=q,
			type_ia_ii_ratio_clauses=type_ia_ii_ratio_clauses,
			type_ia_ii_ratio_weights=type_ia_ii_ratio_weights,
			clause_weight_update_ratio=clause_weight_update_ratio,
			literal_budget=literal_budget,
			and_group_normalization=and_group_normalization,
			hierarchy_structure=hierarchy_structure,
			boost_true_positive_feedback=boost_true_positive_feedback,
			number_of_state_bits=number_of_state_bits,
			append_negated=append_negated,
			grid=grid,
			block=block,
			seed=seed
			)

	def fit(self, X, Y):
		X = X.reshape(X.shape[0], X.shape[1], 1)
		
		self.number_of_outputs = 1
		self.patch_dim = (X.shape[1], 1, 1)

		self.max_y = np.max(Y)
		self.min_y = np.min(Y)
	
		encoded_Y = ((Y - self.min_y)/(self.max_y - self.min_y)*self.T).astype(np.int32)
			
		self._fit(X, encoded_Y)

		return

	def predict(self, X):
		X = X.reshape(X.shape[0], X.shape[1], 1)
		
		return 1.0*(self._score(X)[0,:])*(self.max_y - self.min_y)/(self.T) + self.min_y
