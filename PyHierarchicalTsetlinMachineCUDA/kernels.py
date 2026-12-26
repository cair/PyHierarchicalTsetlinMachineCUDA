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

		__device__ inline void update_component_hierarchy(curandState *localState, int number_of_outputs, int *clause_weight, unsigned int *ta_state, int component_output, int *X, int y, float class_sum)
		{
			int target;
			if (y == THRESHOLD) {
				target = 1;
			} else if (y == -THRESHOLD) {
				target = -1;
			} else {
				target = 1 - 2*(class_sum > y);
			}

			if (target == -1 && curand_uniform(localState) > 1.0*Q/max(1, number_of_outputs-1)) {
				return;
			}

			int sign = (*clause_weight >= 0) - (*clause_weight < 0);
		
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

			if (TYPE_IA_II_RATIO_CLAUSES < 1.0 && target*sign > 0 && component_output) {
				update_probability *= TYPE_IA_II_RATIO_CLAUSES;
			} else if (TYPE_IA_II_RATIO_CLAUSES > 1.0 && target*sign < 0 && component_output) {
				update_probability *= (1.0/TYPE_IA_II_RATIO_CLAUSES);
			}

			if (curand_uniform(localState) <= update_probability) {
				if (target*sign > 0) {
					// Type I Feedback

					int included_literals = number_of_include_actions(ta_state);

					for (int ta_chunk = 0; ta_chunk < TA_CHUNKS_PER_LEAF; ++ta_chunk) {
						// Generate random bit values
						unsigned int la_feedback = 0;
						for (int b = 0; b < INT_SIZE; ++b) {
							if (curand_uniform(localState) <= 1.0/S) {
								la_feedback |= (1 << b);
							}
						}

						if (component_output && included_literals <= LITERAL_BUDGET) {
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
				} else if (target*sign < 0 && component_output) {
					// Type II Feedback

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

		__global__ void propagate_and_group_false_truth_values(float *child_input, float *group_node_output, int number_of_group_nodes, int number_of_group_node_children)
		//__global__ void propagate_and_group_false_truth_values_log(int *child_input, int *group_node_output, int number_of_group_nodes, int number_of_group_node_children)
		{
			int index = blockIdx.x * blockDim.x + threadIdx.x;
			int stride = blockDim.x * gridDim.x;

			// If a group node is false, all children are made false.
			for (int group_node = index; group_node < CLAUSES*number_of_group_nodes; group_node += stride) {			
				if (group_node_output[group_node] == 0) {
					for (int and_factor = 0; and_factor < number_of_group_node_children; ++and_factor) {
						if (child_input[group_node*number_of_group_node_children + and_factor] > 0) {
							child_input[group_node*number_of_group_node_children + and_factor] = 0;	
						}
					}
				}

				if (group_node_output[group_node] == -1) {
					for (int and_factor = 0; and_factor < number_of_group_node_children; ++and_factor) {
						child_input[group_node*number_of_group_node_children + and_factor] = -1;	
					}
				}
			}
		}

		__global__ void propagate_or_group_false_truth_values_convolution(curandState *state, float *child_input, float *group_node_output, int number_of_group_nodes, int number_of_group_node_children)
		{
			int index = blockIdx.x * blockDim.x + threadIdx.x;
			int stride = blockDim.x * gridDim.x;

			int child_input_sum;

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
						int random_child_value = curand(&localState) % child_input_sum;
						child_input_sum = 0;
						for (int or_addend = 0; or_addend < number_of_group_node_children; ++or_addend) {
							child_input_sum += child_input[group_node*number_of_group_node_children + or_addend];
							if (child_input_sum > random_child_value) {
								selected_child = or_addend;
								break;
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
		__global__ void update_hierarchy(curandState *state, int number_of_outputs, unsigned int *global_ta_state, float *clause_output, int *clause_weights, float *component_output, int depth, int *hierarchy_structure_factors, int *hierarchy_structure_type, float *class_sum, int *X, int *y, int example, int stop_clause)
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

					update_component_hierarchy(&localState, number_of_outputs, &clause_weights[class_id*CLAUSES + clause], ta_state, component_output[clause_component] > 0, &Xi[feature_chunk_base], y[example*number_of_outputs + class_id], local_class_sum);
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

code_training = r"""
__device__ inline bool matches(unsigned *ta, int *row)
{
    for (int k = 0; k < TA_CHUNKS_PER_LEAF; ++k) {
        unsigned action = ta[(k + 1) * STATE_BITS - 1];
        if (k == TA_CHUNKS_PER_LEAF - 1) action &= FILTER_HIERARCHICAL;
        if (action & ~row[k]) return false;
    }
    return true;
}

__device__ inline float margin(float total, int weight, float root)
{
    if (LOCAL_UPDATE_P) total = weight * root;
    return fminf(THRESHOLD, fmaxf(-THRESHOLD, total));
}
"""

code_train_tree = r"""
// One block shares all node votes. Thread slots preserve the original RNG
// indices even when there are more clause components than threads.
extern "C" __global__ __launch_bounds__(THREADS) void train_tree(
    curandState *rng, unsigned *states, int *weights, float **output,
    float *score, int *X, int *Y, int *completed, int rows, int type)
{
    const int t = threadIdx.x, owners = CLAUSES * COMPONENTS;
    const int words = TA_CHUNKS_PER_LEAF * STATE_BITS;
    __shared__ float votes[VOTES], total;
    float *roots = votes + VOTES - CLAUSES;
    curandState local[SLOTS];
    unsigned ta[SLOTS][words];
    int base[SLOTS];
    #pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
        int i = t + s * THREADS;
        if (i >= owners) continue;
        local[s] = rng[i];
        for (int j = 0; j < words; ++j) ta[s][j] = states[i * words + j];
        // Alternatives reuse input chunks, groups concatenate them.
        int leaf = i % COMPONENTS, stride = TA_CHUNKS_PER_LEAF;
        base[s] = 0;
        for (int d = 0; d < DEPTH - 1; ++d) {
            if (op[d] == AND_GROUP || op[d] == OR_GROUP) {
                base[s] += (leaf % factor[d]) * stride;
                stride *= factor[d];
            }
            leaf /= factor[d];
        }
    }
    int e = 0;
    for (; e < rows; ++e) {
        int *row = X + (size_t)e * LITERAL_CHUNKS;
        #pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            int i = t + s * THREADS;
            if (i < owners) votes[i] = matches(ta[s], row + base[s]);
        }
        __syncthreads();
        for (int d = 0; d < DEPTH - 1; ++d) {
            bool product = op[d] == AND_GROUP || op[d] == AND_ALTERNATIVES;
            for (int i = t; i < offset[d+2] - offset[d+1]; i += THREADS) {
                float value = product ? 1 : 0;
                for (int j = 0; j < factor[d]; ++j) {
                    float child = votes[offset[d] + i * factor[d] + j];
                    value = product ? value * child : value + child;
                }
                votes[offset[d+1] + i] = value;
            }
            __syncthreads();
        }
        if (t == 0) {
            long long sum = 0, bound = 0;
            for (int c = 0; c < CLAUSES; ++c) {
                long long vote = BINARY_INFERENCE ? (roots[c] > 0) : roots[c];
                long long term = weights[c] * vote;
                sum += term;
                bound += term < 0 ? -term : term;
                if (bound > (1LL << 24)) break;
            }
            total = bound > (1LL << 24) ? NAN : (float)sum;
        }
        // Propagate false ancestors before applying leaf feedback.
        for (int d = DEPTH - 2; d >= 0; --d) {
            for (int i = t; i < offset[d+1] - offset[d]; i += THREADS)
                if (!votes[offset[d+1] + i / factor[d]]) votes[offset[d] + i] = 0;
            __syncthreads();
        }
        if (isnan(total)) break;
        if (t == 0) *score = total;
        #pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            int i = t + s * THREADS, c = i / COMPONENTS;
            if (i < owners)
                update_component_hierarchy(&local[s], 1, weights + c, ta[s], votes[i] > 0,
                    row + base[s], Y[e], margin(total, weights[c], roots[c]));
        }
        __syncthreads();
        if (type == WEIGHTED_TM) {
            // Weight feedback consumes the RNG of the clause index.
            for (int c = t; c < CLAUSES; c += THREADS)
                update_clause_weight(&local[c / THREADS], type, 1, weights + c,
                    roots[c] > 0, Y[e], margin(total, weights[c], roots[c]));
            __syncthreads();
        }
    }
    if (t == 0) *completed = e;
    for (int d = 0; d < DEPTH; ++d)
        for (int i = t; i < offset[d+1] - offset[d]; i += THREADS)
            output[d][i] = votes[offset[d] + i];
    #pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
        int i = t + s * THREADS;
        if (i >= owners) continue;
        rng[i] = local[s];
        for (int j = 0; j < words; ++j) states[i * words + j] = ta[s][j];
    }
}
"""

code_train_flat = r"""
#include <cooperative_groups.h>

__device__ inline long long warp_sum(long long value)
{
    for (int step = 16; step; step /= 2)
        value += __shfl_xor_sync(0xffffffff, value, step);
    return value;
}

// One thread per clause, with the same RNG owner for both feedback steps.
extern "C" __global__ void train_flat(curandState *rng, unsigned *states, int *weights,
    float *leaves, float *roots, float *score, int *X, int *Y, int *completed,
    int rows, int type)
{
    auto grid = cooperative_groups::this_grid();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x % 32, warps = (CLAUSES + 31) / 32;
    const int words = TA_CHUNKS_PER_LEAF * STATE_BITS;
    unsigned ta[words];
    curandState local;
    if (c < CLAUSES) {
        local = rng[c];
        for (int i = 0; i < words; ++i) ta[i] = states[c * words + i];
    }
    int e = 0;
    bool match = false;
    for (; e < rows; ++e) {
        int *row = X + (size_t)e * LITERAL_CHUNKS;
        match = c < CLAUSES && matches(ta, row);

        // Two alternating sets of warp sums fit in roots for CLAUSES >= 32.
        // Readers can finish while faster warps start the next sample.
        longlong2 *partial = (longlong2 *)roots + (e & 1) * warps;
        long long vote = match ? weights[c] : 0;
        long long sum = warp_sum(vote), bound = warp_sum(vote < 0 ? -vote : vote);
        if (lane == 0 && c < CLAUSES)
            partial[c / 32] = make_longlong2(sum, bound);
        grid.sync();
        sum = bound = 0;
        for (int i = lane; i < warps; i += 32) {
            sum += partial[i].x;
            bound += partial[i].y;
        }
        // Resume on the original path if float addition could round differently.
        if (warp_sum(bound) > (1LL << 24)) break;
        float total = warp_sum(sum);
        if (c == 0) *score = total;
        if (c < CLAUSES) {
            float feedback = margin(total, weights[c], match);
            update_component_hierarchy(&local, 1, weights + c, ta, match, row, Y[e], feedback);
            if (type == WEIGHTED_TM)
                update_clause_weight(&local, type, 1, weights + c, match, Y[e], feedback);
        }
    }
    grid.sync(); // All readers are done with the scratch buffer.
    if (c == 0) *completed = e;
    if (c < CLAUSES) {
        roots[c] = leaves[c] = match;
        for (int i = 0; i < words; ++i) states[c * words + i] = ta[i];
        rng[c] = local;
    }
}
"""
