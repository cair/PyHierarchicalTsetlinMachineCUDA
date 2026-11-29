import numpy as np
import sys

m = np.loadtxt(sys.argv[1])

runs = int(m[:,0].max())+1

max_test_accuracies = np.empty(int(runs))
epochs_to_max_test_accuracies = np.empty(int(runs))
held_out_test_accuracies = np.empty(int(runs))

if m.shape[1] > 6:
	max_mean_clause_precisions = np.empty(int(runs))
	max_mean_clause_recalls = np.empty(int(runs))
	epochs_to_max_clause_precisions = np.empty(int(runs))
	epochs_to_max_clause_recalls = np.empty(int(runs))

for run in range(int(runs)):
	i = m[m[:,0]==run][:,2].argmax()
	max_test_accuracies[run] = m[m[:,0]==run][i,2]
	held_out_test_accuracies[run] = m[m[:,0]==run][i,3]
	epochs_to_max_test_accuracies[run] = m[m[:,0]==run][i,1]

	if m.shape[1] > 6:
		i = m[m[:,0]==run][:,20].argmax()
		max_mean_clause_precisions[run] = m[m[:,0]==run][i,20]
		epochs_to_max_clause_precisions[run] = m[m[:,0]==run][i,1]

		i = m[m[:,0]==run][:,21].argmax()
		max_mean_clause_recalls[run] = m[m[:,0]==run][i,21]
		epochs_to_max_clause_recalls[run] = m[m[:,0]==run][i,1]


print("Average max test accuracy %.2f +/- %.2f" % (max_test_accuracies.mean(), 1.96 * max_test_accuracies.std() / np.sqrt(runs)))
print("Average held out test accuracy at max test accuracy %.2f +/- %.2f" % (held_out_test_accuracies.mean(), 1.96 * held_out_test_accuracies.std() / np.sqrt(runs)))
print("Average epochs to max test accuracy %.2f +/- %.2f" % (epochs_to_max_test_accuracies.mean(), 1.96 * epochs_to_max_test_accuracies.std() / np.sqrt(runs)))

if m.shape[1] > 6:
	print()
	print("Average max clause precision %.2f +/- %.2f" % (max_mean_clause_precisions.mean(), 1.96 * max_mean_clause_precisions.std() / np.sqrt(runs)))
	print("Average epochs to max clause precision %.2f +/- %.2f" % (epochs_to_max_clause_precisions.mean(), 1.96 * epochs_to_max_clause_precisions.std() / np.sqrt(runs)))
	print("Average max clause recall %.2f +/- %.2f" % (max_mean_clause_recalls.mean(), 1.96 * max_mean_clause_recalls.std() / np.sqrt(runs)))
	print("Average epochs to max clause recall %.2f +/- %.2f" % (epochs_to_max_clause_recalls.mean(), 1.96 * epochs_to_max_clause_recalls.std() / np.sqrt(runs)))


