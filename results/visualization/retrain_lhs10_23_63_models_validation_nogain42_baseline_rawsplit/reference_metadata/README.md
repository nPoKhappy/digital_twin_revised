# Metadata snapshot used by rawsplit validation reporting

The CSV and source provenance are byte-for-byte copies of the metadata and
provenance originally read from the previous validation experiment. The
report builder checks the CSV against its digest in the provenance before use.
The other paths recorded in the copied provenance are historical references;
their presence is not required to read the snapshot.

The existing rawsplit report and selected-test provenance are unchanged and
retain the source paths and source-code hashes from their original generation.
Rebuilding a report generates new provenance and may require downstream
selection and test artifacts to be regenerated or independently verified.
