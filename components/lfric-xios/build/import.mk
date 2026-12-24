##############################################################################
# (c) Crown copyright 2022 Met Office. All rights reserved.
# The file LICENCE, distributed with this code, contains details of the terms
# under which the code may be used.
##############################################################################
export PROJECT_SOURCE = $(CORE_ROOT_DIR)/components/lfric-xios/source
export IGNORE_DEPENDENCIES += mod_oasis
# Define NO_XIOS to build without the XIOS library. Such a build cannot read or
# write through XIOS, so "use_xios_io" must be .false. in the configuration.
ifndef NO_XIOS
  export IGNORE_DEPENDENCIES += xios icontext mod_wait
  export EXTERNAL_STATIC_LIBRARIES += xios
else
  export XIOS_STAND_IN = $(CORE_ROOT_DIR)/components/lfric-xios/stand-in
endif
export PRE_PROCESS_MACROS += USE_XIOS

.PHONY: import-lfric-xios
import-lfric-xios:
	$Q$(MAKE) $(QUIET_ARG) -f $(LFRIC_BUILD)/extract.mk SOURCE_DIR=$(PROJECT_SOURCE)
ifdef NO_XIOS
	$Q$(MAKE) $(QUIET_ARG) -f $(LFRIC_BUILD)/extract.mk SOURCE_DIR=$(XIOS_STAND_IN)
endif
	$Q$(MAKE) $(QUIET_ARG) -f $(LFRIC_BUILD)/psyclone/psyclone_psykal.mk \
            SOURCE_DIR=$(PROJECT_SOURCE) \
            OPTIMISATION_PATH=$(OPTIMISATION_PATH)
