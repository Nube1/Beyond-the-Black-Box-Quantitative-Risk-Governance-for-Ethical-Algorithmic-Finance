PYTHON ?= python
STUDY := papers/architectural-justice

.PHONY: check reproduce
check:
	$(PYTHON) -m compileall -q $(STUDY)/code
	bash -n $(STUDY)/REPRODUCE.sh
	$(PYTHON) $(STUDY)/code/verify_claims.py

reproduce:
	bash $(STUDY)/REPRODUCE.sh
