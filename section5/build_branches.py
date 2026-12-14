"""Build the high-precision acoustic-branch interpolants (output/branch_*.json).
Usage: python build_branches.py smooth|ap|layers"""
import sys, time
import media, reference

name = sys.argv[1]
t = time.time()
br = reference.AcousticBranch(media.ALL[name]()).build()
print('%s built in %.0f s' % (name, time.time() - t))
