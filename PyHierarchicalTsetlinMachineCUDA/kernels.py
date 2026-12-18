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

code_header = """
	#include <curand_kernel.h>
	
	#define NEG_INFINITY (-1 * INFINITY)

	#define INT_SIZE 32ULL

	#if (LITERALS_PER_LEAF % 32 != 0)
	#define FILTER_HIERARCHICAL (~(0xffffffff << (LITERALS_PER_LEAF % INT_SIZE)))
	#else
	#define FILTER_HIERARCHICAL 0xffffffff
	#endif

	#define VANILLA_TM 0

	#define WEIGHTED_TM 1

	#define COALESCED_TM 2
"""

code_update = """
	extern "C"
    {
		// Optional feedback statistics, switched on from Python (enable_feedback_statistics).
		// Counted per clause component (leaf) and output, for each feedback event:
		//  0: Type Ia eligible (p > 0)           1: of which shared (divisor > 1)
		//  2: Type Ia applied                    3: of which shared (divisor > 1)
		//  4: Type II eligible (p > 0)           5: of which shared (divisor > 1)
		//  6: Type II applied                    7: of which shared (divisor > 1)
		//  8: Type Ib eligible (p > 0)           9: Type Ib applied
		// "Eligible" uses the probability before division by the shared-feedback divisor.
		__device__ int feedback_statistics_enabled = 0;

		// Shared feedback among true OR alternatives (on by default, switched from Python with enable_shared_feedback).
		// When off, the divisor is still propagated and counted as "shared" in the statistics, but not applied.
		__device__ int shared_feedback_enabled = 1;
		__device__ unsigned long long feedback_statistics[10];

		// Optional per-leaf feedback statistics (enable_leaf_feedback_statistics). When the pointer is set,
		// it holds 3 counters per TA team (leaf), indexed by clause*TA_TEAMS + team, counting applied feedback
		// by its effect on the TAs:
		//  0: Type Ia (true leaf, literal budget not exceeded: true literals rewarded towards include)
		//  1: Type Ib (false leaf, or literal budget exceeded: all TAs pushed towards exclude with probability 1/s)
		//  2: Type II (true leaf, false excluded literals pushed towards include)
		// A TA team shared by convolution counts the feedback of all its positions.
		__device__ unsigned int *leaf_feedback_statistics = 0;

    	// Counts number of include actions for a given clause component
	    __device__ inline int number_of_include_actions(unsigned int *ta_state)
	    {
	        int number_of_include_actions = 0;
	        for (int k = 0; k < TA_CHUNKS_PER_LEAF-1; ++k) {
	            unsigned int ta_pos = k*STATE_BITS + STATE_BITS-1;
	            number_of_include_actions += __popc(ta_state[ta_pos]);
	        }
	        unsigned int ta_pos = (TA_CHUNKS_PER_LEAF-1)*STATE_BITS + STATE_BITS-1;
	        number_of_include_actions += __popc(ta_state[ta_pos] & FILTER_HIERARCHICAL);

	        return(number_of_include_actions);
	    }

    	// Increment the states of each of those 32 Tsetlin Automata flagged in the active bit vector.
		__device__ inline void inc(unsigned int *ta_state, int chunk, unsigned int active)
		{
			unsigned int carry, carry_next;
			int id = chunk*STATE_BITS;
			carry = active;
			for (int b = 0; b < STATE_BITS; ++b) {
				if (carry == 0)
					break;

				carry_next = ta_state[id + b] & carry; // Sets carry bits (overflow) passing on to next bit
				ta_state[id + b] = ta_state[id + b] ^ carry; // Performs increments with XOR
				carry = carry_next;
			}

			if (carry > 0) {
				for (int b = 0; b < STATE_BITS; ++b) {
					ta_state[id + b] |= carry;
				}
			}   
		}

		// Decrement the states of each of those 32 Tsetlin Automata flagged in the active bit vector.
		__device__ inline void dec(unsigned int *ta_state, int chunk, unsigned int active)
		{
			unsigned int carry, carry_next;
			int id = chunk*STATE_BITS;
			carry = active;
			for (int b = 0; b < STATE_BITS; ++b) {
				if (carry == 0)
					break;
				carry_next = (~ta_state[id + b]) & carry; // Sets carry bits (overflow) passing on to next bit
				ta_state[id + b] = ta_state[id + b] ^ carry; // Performs increments with XOR
				carry = carry_next;
			}

			if (carry > 0) {
				for (int b = 0; b < STATE_BITS; ++b) {
					ta_state[id + b] &= ~carry;
				}
			} 
		}

		__device__ inline void update_clause_weight(curandState *localState, int tm_type, int number_of_outputs, int *clause_weight, int clause_output, int y, float class_sum)
		{			
			int target;
			if (y == THRESHOLD) {
				target = 1;
			} else if (y == -THRESHOLD) {
				target = -1;
			} else {
				target = 1 - 2*(class_sum > y);
			}

			if (target == -1 && curand_uniform(localState) > 1.0/max(1, number_of_outputs-1)) {
				return;
			}

			if (Q > 1.0 && target == 1 && curand_uniform(localState) > 1.0/Q) {
				return;
			} else if (Q < 1.0 && target == -1 && curand_uniform(localState) > Q) {
				return;
			}

			int sign = (*clause_weight >= 0) - (*clause_weight < 0);
		
			float update_probability;
			#if CONSTANT_UPDATE_P == 1
				update_probability = 1.0;
			#else
				if (CLAUSE_WEIGHT_UPDATE_RATIO <= 1.0) {
					update_probability = fabsf(y - class_sum)/(2*THRESHOLD);
				} else {
					update_probability = (1.0/CLAUSE_WEIGHT_UPDATE_RATIO)*fabsf(y - class_sum)/(2*THRESHOLD);
				}
			#endif

			if (TYPE_IA_II_RATIO_WEIGHTS < 1.0 && target*sign > 0 && clause_output) {
				update_probability *= TYPE_IA_II_RATIO_WEIGHTS;
			} else if (TYPE_IA_II_RATIO_WEIGHTS > 1.0 && target*sign < 0 && clause_output) {
				update_probability *= (1.0/TYPE_IA_II_RATIO_WEIGHTS);
			}

			if (curand_uniform(localState) <= update_probability) {
				if (target*sign > 0) {
					#if CLIP_WEIGHTS == 1
						if (clause_output && abs(*clause_weight) < THRESHOLD) {
							(*clause_weight) += sign;
						}
					#else
						if (clause_output && abs(*clause_weight) < INT_MAX) {
							(*clause_weight) += sign;
						}
					#endif
				} else if (target*sign < 0 && clause_output) {
					// Type II Feedback

					(*clause_weight) -= sign;
					
					#if FLIP_POLARITY == 0
						if (*clause_weight == 0) {
							*clause_weight += sign;
						}
					#endif
				}
			}
		}

		__device__ inline void update_component_hierarchy(curandState *localState, int number_of_outputs, int *clause_weight, unsigned int *ta_state, float component_output, int *X, int y, float local_class_sum, float global_class_sum, unsigned int *leaf_statistics, float s)
		{
			int target;
			if (y == THRESHOLD) {
				target = 1;
			} else if (y == -THRESHOLD) {
				target = -1;
			} else {
				target = 1 - 2*(global_class_sum > y);
			}

			if (target == -1 && curand_uniform(localState) > 1.0*Q/max(1, number_of_outputs-1)) {
				return;
			}

			int sign = (*clause_weight >= 0) - (*clause_weight < 0);
		
			float class_sum;
			if (target*sign < 0) {
				class_sum = local_class_sum; //global_class_sum;
			} else {
				class_sum = local_class_sum;
			}

			float update_probability;
			#if CONSTANT_UPDATE_P == 1
				update_probability = 1.0;
			#else
				if (CLAUSE_WEIGHT_UPDATE_RATIO < 1.0) {
					update_probability = CLAUSE_WEIGHT_UPDATE_RATIO*fabsf(y - class_sum)/(2*THRESHOLD);
				} else {
					update_probability = fabsf(y - class_sum)/(2*THRESHOLD);
				}
			#endif

			if (TYPE_IA_II_RATIO_CLAUSES < 1.0 && target*sign > 0 && component_output > 0.0) {
				update_probability *= TYPE_IA_II_RATIO_CLAUSES;
			} else if (TYPE_IA_II_RATIO_CLAUSES > 1.0 && target*sign < 0 && component_output > 0.0) {
				update_probability *= (1.0/TYPE_IA_II_RATIO_CLAUSES);
			}

			// Feedback statistics: event type (0 = Ia, 1 = II, 2 = Ib, -1 = none)
			int event = -1;
			if (target*sign > 0) {
				event = component_output > 0.0 ? 0 : 2;
			} else if (component_output > 0.0) {
				event = 1;
			}
			int shared = component_output > 1.0;
			int record = feedback_statistics_enabled && event >= 0 && update_probability > 0.0;
			if (record) {
				if (event == 2) {
					atomicAdd(&feedback_statistics[8], 1ULL);
				} else {
					atomicAdd(&feedback_statistics[event*4], 1ULL);
					if (shared) {
						atomicAdd(&feedback_statistics[event*4 + 1], 1ULL);
					}
				}
			}

			if (shared_feedback_enabled && component_output > 0.0) {
				update_probability *= 1.0 / component_output;
			}

			if (curand_uniform(localState) <= update_probability) {
				if (record) {
					if (event == 2) {
						atomicAdd(&feedback_statistics[9], 1ULL);
					} else {
						atomicAdd(&feedback_statistics[event*4 + 2], 1ULL);
						if (shared) {
							atomicAdd(&feedback_statistics[event*4 + 3], 1ULL);
						}
					}
				}

				if (target*sign > 0) {
					// Type I Feedback

					int included_literals = number_of_include_actions(ta_state);

					if (leaf_statistics) {
						atomicAdd(&leaf_statistics[(component_output > 0.0 && included_literals <= LITERAL_BUDGET) ? 0 : 1], 1U);
					}

					for (int ta_chunk = 0; ta_chunk < TA_CHUNKS_PER_LEAF; ++ta_chunk) {
						// Generate random bit values
						unsigned int la_feedback = 0;
						for (int b = 0; b < INT_SIZE; ++b) {
							if (curand_uniform(localState) <= 1.0/s) {
								la_feedback |= (1 << b);
							}
						}

						if (component_output > 0.0 && included_literals <= LITERAL_BUDGET) {
							#if BOOST_TRUE_POSITIVE_FEEDBACK == 1
								inc(ta_state, ta_chunk, X[ta_chunk]);
							#else
								inc(ta_state, ta_chunk, X[ta_chunk] & (~la_feedback));
							#endif

							dec(ta_state, ta_chunk, (~X[ta_chunk]) & la_feedback);
						} else {
							dec(ta_state, ta_chunk, la_feedback);
						}
					}
				} else if (target*sign < 0 && component_output > 0.0) {
					// Type II Feedback

					if (leaf_statistics) {
						atomicAdd(&leaf_statistics[2], 1U);
					}

					for (int ta_chunk = 0; ta_chunk < TA_CHUNKS_PER_LEAF; ++ta_chunk) {
						inc(ta_state, ta_chunk, (~X[ta_chunk]) & (~ta_state[ta_chunk*STATE_BITS + STATE_BITS - 1]));
					}
				}
			}
		}

		// Evaluate example
		__global__ void evaluate_leaves(unsigned int *global_ta_state, int *component_weights, float *global_component_output, int depth, int *hierarchy_structure_factors, int *hierarchy_structure_type, int *X, int example)
		{
			int index = blockIdx.x * blockDim.x + threadIdx.x;
			int stride = blockDim.x * gridDim.x;

			int *Xi = &X[(unsigned long long)example*LITERAL_CHUNKS];

			// Evaluate each clause component (leaf) in separate threads
			for (int clause_component = index; clause_component < CLAUSES*COMPONENTS; clause_component += stride) {
				int clause = clause_component / COMPONENTS;
				int component = clause_component % COMPONENTS;

				int component_remainder = component;
				int feature_chunk_base = 0;
				int ta_chunk_base = 0;
				int size_feature_chunk_base = 1;
				int size_ta_chunk_base = 1;
				for (int d = 0; d < depth-1; ++d) {
					int depth_d_node_index = component_remainder % hierarchy_structure_factors[d]; // Extract local index of node at depth d (the child index)
					component_remainder = component_remainder / hierarchy_structure_factors[d]; // Move up the hierarchy to prepare for finding the local node index at depth d+1

					// Support multiple Tsetlin Automata teams operating on the same feature chunks to create alternatives.
					if ((hierarchy_structure_type[d] != OR_ALTERNATIVES) && (hierarchy_structure_type[d] != AND_ALTERNATIVES)) {
						feature_chunk_base += size_feature_chunk_base * depth_d_node_index * TA_CHUNKS_PER_LEAF; // Identify correct part of the sub-hierarchy (through flattening)
						size_feature_chunk_base *= hierarchy_structure_factors[d]; // Identify how many nodes to jump to skip from one child to the next when indexing at the next depth level
					}

					// Support reuse of the same Tsetlin Automata when doing OR to group different feature chunks
					if (hierarchy_structure_type[d] != OR_GROUP_CONVOLUTION) {
						ta_chunk_base += size_ta_chunk_base * depth_d_node_index * TA_CHUNKS_PER_LEAF;
						size_ta_chunk_base *= hierarchy_structure_factors[d];
					}
				}

				// Get state of current ta team component
				unsigned int *ta_state = &global_ta_state[clause*TA_TEAMS*TA_CHUNKS_PER_LEAF*STATE_BITS + ta_chunk_base*STATE_BITS];

				// Evaluate clause component

				float component_output = 1;
				for (int ta_chunk = 0; ta_chunk < TA_CHUNKS_PER_LEAF-1; ++ta_chunk) {
					// Compare the TA state of the component (leaf) against the corresponding part of the feature vector
					
					if ((ta_state[ta_chunk*STATE_BITS + STATE_BITS - 1] & Xi[feature_chunk_base + ta_chunk]) != ta_state[ta_chunk*STATE_BITS + STATE_BITS - 1]) {
					component_output = 0;
							
						break;
					}
				}

				if ((ta_state[(TA_CHUNKS_PER_LEAF-1)*STATE_BITS + STATE_BITS - 1] & Xi[feature_chunk_base + TA_CHUNKS_PER_LEAF-1] & FILTER_HIERARCHICAL) != (ta_state[(TA_CHUNKS_PER_LEAF-1)*STATE_BITS + STATE_BITS - 1] & FILTER_HIERARCHICAL)) {
					component_output = 0;
				}

				global_component_output[clause_component] = component_output;
			}
		}

		__global__ void evaluate_or_groups(float *child_input, float *or_group_node_output, int number_of_or_group_nodes, int number_of_or_group_addends)
		{
			int index = blockIdx.x * blockDim.x + threadIdx.x;
			int stride = blockDim.x * gridDim.x;

			// Add up the votes of each OR node child
			for (int or_group_node = index; or_group_node < CLAUSES*number_of_or_group_nodes; or_group_node += stride) {
				// Add OR addends

				int or_alternatives_vote_sum = 0;
				for (int or_addend = 0; or_addend < number_of_or_group_addends; ++or_addend) {
					// Aggregate votes from each child node through addition

					or_alternatives_vote_sum += child_input[or_group_node*number_of_or_group_addends + or_addend];
				}

				or_group_node_output[or_group_node] = or_alternatives_vote_sum;
			}
		}

		__global__ void evaluate_or_groups_convolution(float *child_input, float *or_group_node_output, int number_of_or_group_nodes, int number_of_or_group_addends)
		{
			int index = blockIdx.x * blockDim.x + threadIdx.x;
			int stride = blockDim.x * gridDim.x;

			// Add up the votes of each OR node child
			for (int or_group_node = index; or_group_node < CLAUSES*number_of_or_group_nodes; or_group_node += stride) {
				// Add OR addends

				int max_vote_sum = 0;
        
				for (int or_addend = 0; or_addend < number_of_or_group_addends; ++or_addend) {
					// Aggregate votes from each child node through addition

					if (child_input[or_group_node*number_of_or_group_addends + or_addend] > max_vote_sum) {
						max_vote_sum = child_input[or_group_node*number_of_or_group_addends + or_addend];
					}
				}

				or_group_node_output[or_group_node] = max_vote_sum;
			}
		}

		__global__ void evaluate_and_groups(float *child_input, float *and_group_node_output, int number_of_and_group_nodes, int number_of_and_group_factors)
		{
			int index = blockIdx.x * blockDim.x + threadIdx.x;
			int stride = blockDim.x * gridDim.x;

			// Multiply the votes from the children of each AND node
			for (int and_group_node = index; and_group_node < CLAUSES*number_of_and_group_nodes; and_group_node += stride) {
				// Multiply and factors

				float and_group_vote_product = 1;
				for (int and_factor = 0; and_factor < number_of_and_group_factors; ++and_factor) {
					// Aggregate votes from each child node through multiplication
					
					#if AND_GROUP_NORMALIZATION == 1
						and_group_vote_product *= powf(child_input[and_group_node*number_of_and_group_factors + and_factor], 1.0/number_of_and_group_factors);
				 	#else
				 		and_group_vote_product *= child_input[and_group_node*number_of_and_group_factors + and_factor];
				 	#endif	
				}
				
				and_group_node_output[and_group_node] = and_group_vote_product;
			}
		}

		__global__ void propagate_and_group_false_truth_values(float *child_input, float *group_node_output, int number_of_group_nodes, int number_of_group_node_children, int root)
		{
			int index = blockIdx.x * blockDim.x + threadIdx.x;
			int stride = blockDim.x * gridDim.x;

			// If a group node is false, all children are made false.
			for (int group_node = index; group_node < CLAUSES*number_of_group_nodes; group_node += stride) {
				if (group_node_output[group_node] > 0) {
					for (int and_factor = 0; and_factor < number_of_group_node_children; ++and_factor) {
						if (child_input[group_node*number_of_group_node_children + and_factor] > 0) {
							if (root) {
								child_input[group_node*number_of_group_node_children + and_factor] = 1;
							} else {
								child_input[group_node*number_of_group_node_children + and_factor] = group_node_output[group_node];	
							}
						}
					}
				} else if (group_node_output[group_node] == 0) {
					for (int and_factor = 0; and_factor < number_of_group_node_children; ++and_factor) {
						if (child_input[group_node*number_of_group_node_children + and_factor] > 0) {
							child_input[group_node*number_of_group_node_children + and_factor] = 0;	
						}
					}
				} else if (group_node_output[group_node] == -1) {
					for (int and_factor = 0; and_factor < number_of_group_node_children; ++and_factor) {
						child_input[group_node*number_of_group_node_children + and_factor] = -1;	
					}
				}
			}
		}

		__global__ void propagate_or_alternatives_false_truth_values(curandState *state, float *child_input, float *group_node_output, int number_of_group_nodes, int number_of_group_node_children, int root)
		{
			int index = blockIdx.x * blockDim.x + threadIdx.x;
			int stride = blockDim.x * gridDim.x;

			/* Copy state to local memory for efficiency */  
			curandState localState = state[index];

			// If a group node is false, all children are made false.
			for (int group_node = index; group_node < CLAUSES*number_of_group_nodes; group_node += stride) {			
				if (group_node_output[group_node] > 0) {
					/*float child_input_sum = 0;
					for (int or_addend = 0; or_addend < number_of_group_node_children; ++or_addend) {
						if (child_input[group_node*number_of_group_node_children + or_addend] > 0) {
							child_input_sum += child_input[group_node*number_of_group_node_children + or_addend];
						}
					}

					float random_child_value = curand_uniform(&localState) * child_input_sum;
					int selected_child = -1;
					child_input_sum = 0.0;
					for (int or_addend = 0; or_addend < number_of_group_node_children; ++or_addend) {
						if (child_input[group_node*number_of_group_node_children + or_addend] > 0) {
							child_input_sum += child_input[group_node*number_of_group_node_children + or_addend];
							if (child_input_sum >= random_child_value) {
								selected_child = or_addend;
    							break;
							}
						}
					}

					for (int or_addend = 0; or_addend < number_of_group_node_children; ++or_addend) {
						if (child_input[group_node*number_of_group_node_children + or_addend] > 0) {
							if (selected_child != or_addend) {
								child_input[group_node*number_of_group_node_children + or_addend] = -1;
							} else {
								child_input[group_node*number_of_group_node_children + or_addend] = 1;
							}
						}
					}*/

					/*int true_or_alternatives = 0;
					int random_start = curand(&localState) % number_of_group_node_children;
					for (int i = 0; i < number_of_group_node_children; ++i) {
						int and_factor = (i + random_start) % number_of_group_node_children;
						if (child_input[group_node*number_of_group_node_children + and_factor] > 0) {
							++true_or_alternatives;

							if (true_or_alternatives == 1) {
								child_input[group_node*number_of_group_node_children + and_factor] = 1;
							} else {
								child_input[group_node*number_of_group_node_children + and_factor] = -1;
							}
						}
					}*/

					/*int selected_true_or_alternative = curand(&localState) % true_or_alternatives;

					true_or_alternatives = 0;
					for (int and_factor = 0; and_factor < number_of_group_node_children; ++and_factor) {
						if (child_input[group_node*number_of_group_node_children + and_factor] > 0) {
							if (true_or_alternatives == selected_true_or_alternative) {
								child_input[group_node*number_of_group_node_children + and_factor] = 1;
							} else {
								child_input[group_node*number_of_group_node_children + and_factor] = -1;
							}
							++true_or_alternatives;
						}
					} */

					/* ORIGINAL */
					int true_or_alternatives = 0;
					for (int and_factor = 0; and_factor < number_of_group_node_children; ++and_factor) {
						if (child_input[group_node*number_of_group_node_children + and_factor] > 0) {
							++true_or_alternatives;
						}
					}

					for (int and_factor = 0; and_factor < number_of_group_node_children; ++and_factor) {
						if (child_input[group_node*number_of_group_node_children + and_factor] > 0) {
							if (root) {
								child_input[group_node*number_of_group_node_children + and_factor] = true_or_alternatives;
							} else {
								child_input[group_node*number_of_group_node_children + and_factor] = true_or_alternatives * group_node_output[group_node];
							}
						}
					}
					
				} else if (group_node_output[group_node] == 0) {
					for (int and_factor = 0; and_factor < number_of_group_node_children; ++and_factor) {
						if (child_input[group_node*number_of_group_node_children + and_factor] > 0) {
							child_input[group_node*number_of_group_node_children + and_factor] = 0;	
						}
					}
				} else if (group_node_output[group_node] == -1) {
					for (int and_factor = 0; and_factor < number_of_group_node_children; ++and_factor) {
						child_input[group_node*number_of_group_node_children + and_factor] = -1;	
					}
				}
			}

			state[index] = localState;
		}

		__global__ void propagate_or_group_false_truth_values_convolution(curandState *state, float *child_input, float *group_node_output, int number_of_group_nodes, int number_of_group_node_children, int root)
		{
			int index = blockIdx.x * blockDim.x + threadIdx.x;
			int stride = blockDim.x * gridDim.x;

			float child_input_sum;

			/* Copy state to local memory for efficiency */  
			curandState localState = state[index];

			// If a group node is false, all children are made false.
			for (int group_node = index; group_node < CLAUSES*number_of_group_nodes; group_node += stride) {
				if (group_node_output[group_node] == -1) {
					for (int or_addend = 0; or_addend < number_of_group_node_children; ++or_addend) {
						child_input[group_node*number_of_group_node_children + or_addend] = -1;	
					}
				}  else if (group_node_output[group_node] == 0) {
					for (int or_addend = 0; or_addend < number_of_group_node_children; ++or_addend) {
						if (child_input[group_node*number_of_group_node_children + or_addend] > 0) {
							child_input[group_node*number_of_group_node_children + or_addend] = 0;	
						}
					}
				} else {
					child_input_sum = 0;
					for (int or_addend = 0; or_addend < number_of_group_node_children; ++or_addend) {
						if (child_input[group_node*number_of_group_node_children + or_addend] > 0) {
							child_input_sum += child_input[group_node*number_of_group_node_children + or_addend];
						}
					}
				}

				// Skip node if "turned off" (-1)
				if (group_node_output[group_node] != -1) {
					int selected_child;
					if (group_node_output[group_node] > 0) {
						float random_child_value = curand_uniform(&localState) * child_input_sum;
						child_input_sum = 0.0;
						for (int or_addend = 0; or_addend < number_of_group_node_children; ++or_addend) {
    						child_input_sum += child_input[group_node*number_of_group_node_children + or_addend];
    						if (child_input_sum >= random_child_value) {
    							selected_child = or_addend;
        						break;
    						}
						}

						for (int and_factor = 0; and_factor < number_of_group_node_children; ++and_factor) {
							if (child_input[group_node*number_of_group_node_children + and_factor] > 0) {
								if (root) {
									child_input[group_node*number_of_group_node_children + and_factor] = 1;
								} else {
									child_input[group_node*number_of_group_node_children + and_factor] = group_node_output[group_node];
								}
							}
						}
					} else {
						selected_child = curand(&localState) % number_of_group_node_children;
					}
					
					// "Turn off" the sub-hierarchies that were not selected 
					for (int or_addend = 0; or_addend < number_of_group_node_children; ++or_addend) {
						if (selected_child != or_addend) {
							child_input[group_node*number_of_group_node_children + or_addend] = -1;
						}
					}
				}
			}

			state[index] = localState;
		}

		__global__ void evaluate_or_alternatives(float *child_input, float *or_alternatives_node_output, int number_of_or_alternatives_nodes, int number_of_or_alternatives)
		//__global__ void evaluate_or_alternatives_log(int *child_input, int *or_alternatives_node_output, int number_of_or_alternatives_nodes, int number_of_or_alternatives)
		{
			int index = blockIdx.x * blockDim.x + threadIdx.x;
			int stride = blockDim.x * gridDim.x;

			// Add up the votes from the children of each OR node
			for (int or_alternatives_node = index; or_alternatives_node < CLAUSES*number_of_or_alternatives_nodes; or_alternatives_node += stride) {
				// Sum up votes from each or alternative
				int or_alternatives_vote_sum = 0;
				for (int or_alternative = 0; or_alternative < number_of_or_alternatives; ++or_alternative) {
					// Aggregate same input or alternatives through summation						
					or_alternatives_vote_sum += child_input[or_alternatives_node * number_of_or_alternatives + or_alternative];
				}

				// Store vote sum as node output
				or_alternatives_node_output[or_alternatives_node] = or_alternatives_vote_sum;
			}
		}

		__global__ void max_clause_output(int number_of_outputs, float *clause_output, float *clause_output_max)
		{
			int index = blockIdx.x * blockDim.x + threadIdx.x;
			int stride = blockDim.x * gridDim.x;

			// Add up the votes from each clause
			for (int clause = index; clause < CLAUSES; clause += stride) {
				atomicMax((int *)&clause_output_max[0], __float_as_int(clause_output[clause]));
			}
		}

		__global__ void evaluate_final(int number_of_outputs, float *clause_output, int *clause_weights, float *class_sum, int stop_clause)
		{
			int index = blockIdx.x * blockDim.x + threadIdx.x;
			int stride = blockDim.x * gridDim.x;

			// Add up the votes from each clause

			for (int clause = index; clause < stop_clause; clause += stride) {
				if (clause_output[clause]) {
					for (int class_id = 0; class_id < number_of_outputs; ++class_id) {
						#if BINARY_INFERENCE == 0
							atomicAdd(&class_sum[class_id], (float) clause_weights[class_id*CLAUSES + clause] * clause_output[clause]);
						#else
							atomicAdd(&class_sum[class_id], (float) clause_weights[class_id*CLAUSES + clause]);
						#endif
					}	
				}
			}
		}

		__global__ void rescale_final(int number_of_outputs, float *clause_output_max, float *class_sum)
		{
			int index = blockIdx.x * blockDim.x + threadIdx.x;
			int stride = blockDim.x * gridDim.x;

			// Add up the votes from each clause

			if (clause_output_max[0] > NEG_INFINITY) {
				for (int class_id = index; class_id < number_of_outputs; class_id += stride) {
					float rescaled_abs_class_sum = log2f(fabsf(class_sum[class_id])) + clause_output_max[0];
					if (rescaled_abs_class_sum >= log2f(THRESHOLD)) {
						if (class_sum[class_id] >= 0) {
							class_sum[class_id] = THRESHOLD;
						} else {
							class_sum[class_id] = -1*THRESHOLD;
						}
					} else {
						class_sum[class_id] = class_sum[class_id] * exp2f(clause_output_max[0]);
					}
				}
			}
		}

		// Update state of Tsetlin Automata team
		__global__ void update_hierarchy(curandState *state, int number_of_outputs, unsigned int *global_ta_state, float *clause_output, int *clause_weights, float *component_output, int depth, int *hierarchy_structure_factors, int *hierarchy_structure_type, float *class_sum, int *X, int *y, int example, int stop_clause, float s)
		{
			int index = blockIdx.x * blockDim.x + threadIdx.x;
			int stride = blockDim.x * gridDim.x;

			/* Copy state to local memory for efficiency */  
			curandState localState = state[index];
			
			int *Xi = &X[(unsigned long long)example*LITERAL_CHUNKS];

			// Calculate clause output first
			for (int clause_component = index; clause_component < CLAUSES*COMPONENTS; clause_component += stride) {
				if (component_output[clause_component] == -1) {
					continue;
				}

				int clause = clause_component / COMPONENTS;
				int component = clause_component % COMPONENTS;

				if (clause >= stop_clause) {
					break;
				}

 				// Get state of current clause component

				int component_remainder = component;
				int feature_chunk_base = 0;
				int ta_chunk_base = 0;
				int size_feature_chunk_base = 1;
				int size_ta_chunk_base = 1;
				for (int d = 0; d < depth-1; ++d) {
					int depth_d_node_index = component_remainder % hierarchy_structure_factors[d];
					component_remainder = component_remainder / hierarchy_structure_factors[d];

					if ((hierarchy_structure_type[d] != OR_ALTERNATIVES) && (hierarchy_structure_type[d] != AND_ALTERNATIVES)) {
						feature_chunk_base += size_feature_chunk_base * depth_d_node_index * TA_CHUNKS_PER_LEAF;
						size_feature_chunk_base *= hierarchy_structure_factors[d];
					}

					if (hierarchy_structure_type[d] != OR_GROUP_CONVOLUTION) {
						ta_chunk_base += size_ta_chunk_base * depth_d_node_index * TA_CHUNKS_PER_LEAF;
						size_ta_chunk_base *= hierarchy_structure_factors[d];
					}
				}

				// Get state of current ta team component
				unsigned int *ta_state = &global_ta_state[clause*TA_TEAMS*TA_CHUNKS_PER_LEAF*STATE_BITS + ta_chunk_base*STATE_BITS];

				unsigned int *leaf_statistics = leaf_feedback_statistics ? &leaf_feedback_statistics[((unsigned long long)clause*TA_TEAMS + ta_chunk_base/TA_CHUNKS_PER_LEAF)*3] : 0;

				for (unsigned long long class_id = 0; class_id < number_of_outputs; ++class_id) {
					#if LOCAL_UPDATE_P
						float local_class_sum = clause_weights[class_id*CLAUSES + clause] * clause_output[clause];
					#else
						float local_class_sum = class_sum[class_id];
					#endif
					
					float global_class_sum = class_sum[class_id];


					if (local_class_sum > THRESHOLD) {
						local_class_sum = THRESHOLD;
					} else if (local_class_sum < -THRESHOLD) {
						local_class_sum = -THRESHOLD;
					}

					if (global_class_sum > THRESHOLD) {
						global_class_sum = THRESHOLD;
					} else if (global_class_sum < -THRESHOLD) {
						global_class_sum = -THRESHOLD;
					}

					update_component_hierarchy(&localState, number_of_outputs, &clause_weights[class_id*CLAUSES + clause], ta_state, component_output[clause_component], &Xi[feature_chunk_base], y[example*number_of_outputs + class_id], local_class_sum, global_class_sum, leaf_statistics, s);
				}
			}
		
			state[index] = localState;
		}

		// Update state of Tsetlin Automata team
		__global__ void update_weights(curandState *state, int tm_type, int number_of_outputs, int *clause_weights, float *clause_output, float *class_sum, int *y, int example, int stop_clause)
		{
			int index = blockIdx.x * blockDim.x + threadIdx.x;
			int stride = blockDim.x * gridDim.x;

			/* Copy state to local memory for efficiency */  
			curandState localState = state[index];

			for (unsigned long long clause = index; clause < stop_clause; clause += stride) {
				for (unsigned long long class_id = 0; class_id < number_of_outputs; ++class_id) {
					#if LOCAL_UPDATE_P
						float local_class_sum = clause_weights[class_id*CLAUSES + clause] * clause_output[clause];
					#else
						float local_class_sum = class_sum[class_id];
					#endif

					if (local_class_sum > THRESHOLD) {
						local_class_sum = THRESHOLD;
					} else if (local_class_sum < -THRESHOLD) {
						local_class_sum = -THRESHOLD;
					}

					update_clause_weight(&localState, tm_type, number_of_outputs, &clause_weights[class_id*CLAUSES + clause], clause_output[clause] > 0, y[example*number_of_outputs + class_id], local_class_sum);
				}
			}
		
			state[index] = localState;
		}
    }
"""

code_prepare = """
	extern "C"
    {
		__global__ void prepare_weights(curandState *state, int tm_type, int number_of_outputs, int *clause_weights)
		{
			int index = blockIdx.x * blockDim.x + threadIdx.x;
			int stride = blockDim.x * gridDim.x;

			curandState localState = state[index];

			for (unsigned long long clause = index; clause < CLAUSES; clause += stride) {
				for (unsigned long long class_id = 0; class_id < number_of_outputs; ++class_id) {
					#if NEGATIVE_CLAUSES == 1
						if (tm_type == COALESCED_TM) {
							clause_weights[class_id*CLAUSES + clause] = 1 - 2 * (curand(&localState) % 2);
						} else {
							clause_weights[class_id*CLAUSES + clause] = 1 - 2 * (clause % 2);
						}
					#else
						clause_weights[class_id*CLAUSES + clause] = 1;
					#endif
				}
			}
				
			state[index] = localState;
		}

		__global__ void prepare_hierarchy(int number_of_outputs, unsigned int *global_ta_state)
		{
			int index = blockIdx.x * blockDim.x + threadIdx.x;
			int stride = blockDim.x * gridDim.x;

			for (int clause_team = index; clause_team < CLAUSES*TA_TEAMS; clause_team += stride) {
				// Get state of current ta team
				unsigned int *ta_state = &global_ta_state[clause_team*TA_CHUNKS_PER_LEAF*STATE_BITS];
				for (int ta_chunk = 0; ta_chunk < TA_CHUNKS_PER_LEAF; ++ta_chunk) {
					for (int b = 0; b < STATE_BITS-1; ++b) {
						ta_state[ta_chunk*STATE_BITS + b] = ~0;
					}
					ta_state[ta_chunk*STATE_BITS + STATE_BITS - 1] = 0;
				}
			}
		}
	}
"""

code_encode = """
	#include <curand_kernel.h>

	extern "C"
    {
		__global__ void select_rows(const unsigned int *X, const unsigned long long *rows, unsigned int *selected_X, int columns, int number_of_rows)
		{
			for (int row = blockIdx.x; row < number_of_rows; row += gridDim.x) {
				for (int column = threadIdx.x; column < columns; column += blockDim.x) {
					selected_X[(unsigned long long)row * columns + column] = X[(unsigned long long)rows[row] * columns + column];
				}
			}
		}

		__global__ void prepare_encode_hierarchy(unsigned int *X, unsigned int *encoded_X, int number_of_literal_chunks, int number_of_examples)
		{
			int index = blockIdx.x * blockDim.x + threadIdx.x;
			int stride = blockDim.x * gridDim.x;

			for (unsigned long long i = index; i < number_of_examples * number_of_literal_chunks; i += stride) {
				encoded_X[i] = 0;
			}
		}

		__global__ void encode_hierarchy(unsigned int *X, unsigned int *encoded_X, int number_of_features, int number_of_literal_chunks, int number_of_leaves, int number_of_features_per_leaf, int number_of_literal_chunks_per_leaf, int append_negated, int number_of_examples)
		{
			int index = blockIdx.x * blockDim.x + threadIdx.x;
			int stride = blockDim.x * gridDim.x;

			unsigned int *Xi;
			unsigned int *encoded_Xi;

			for (unsigned long long i = index; i < number_of_examples; i += stride) {
				Xi = &X[i*number_of_features];
				encoded_Xi = &encoded_X[i*number_of_literal_chunks];

				for (int j = 0; j < number_of_features / number_of_features_per_leaf; ++j) {
					for (int k = 0; k < number_of_features_per_leaf; ++k) {
						if (Xi[j*number_of_features_per_leaf + k] == 1) {
							int leaf_chunk_nr = k / 32;
							int leaf_chunk_pos = k % 32;
							encoded_Xi[j*number_of_literal_chunks_per_leaf + leaf_chunk_nr] |= (1 << leaf_chunk_pos);
						} else if (append_negated) {
							int leaf_chunk_nr = (k + number_of_features_per_leaf) / 32;
							int leaf_chunk_pos = (k + number_of_features_per_leaf) % 32;
							encoded_Xi[j*number_of_literal_chunks_per_leaf + leaf_chunk_nr] |= (1 << leaf_chunk_pos);
						}
					}
				}
			} 
		}
	}
"""

code_transform = """
	extern "C"
    {
		// Transform examples
		__global__ void transform(unsigned int *global_ta_state, int *X, int *transformed_X)
		{
			int index = blockIdx.x * blockDim.x + threadIdx.x;
			int stride = blockDim.x * gridDim.x;

			// To be updated
		}
	}
"""

code_clauses = """
	extern "C" __global__ void get_ta_states(const unsigned int* global_ta_state, unsigned int* unpacked_states) {
		int index = blockIdx.x * blockDim.x + threadIdx.x;
		int stride = blockDim.x * gridDim.x;

		for (unsigned long long i = index; i < 1LLU * CLAUSES * TA_TEAMS * LITERALS_PER_LEAF; i += stride) {
			unsigned long long clause = i / (TA_TEAMS * LITERALS_PER_LEAF);
			unsigned long long comp   = (i / LITERALS_PER_LEAF) % TA_TEAMS;
			unsigned long long ta_idx = i % LITERALS_PER_LEAF;

			int chunk   = ta_idx / 32;
			int bit_pos = ta_idx % 32;

			unsigned int state = 0;
			for (int b = 0; b < STATE_BITS; ++b) {
				unsigned int plane = global_ta_state[
					(clause * TA_TEAMS * TA_CHUNKS_PER_LEAF * STATE_BITS) +
					(comp   * TA_CHUNKS_PER_LEAF * STATE_BITS) +
					(chunk  * STATE_BITS) + b
				];
				if (plane & (1U << bit_pos)) state |= (1U << b);
			}

			unpacked_states[(clause * TA_TEAMS * LITERALS_PER_LEAF) + (comp * LITERALS_PER_LEAF) + ta_idx] = state;
		}
	}
"""
