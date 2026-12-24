import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from evaluation import markers
from evaluation.evaluate import check_shared_dir


class TestDefaultProcessNum(unittest.TestCase):
    """
    How many processes the ORF finder and hmmsearch are given when the caller asks for -1
    """

    def test_the_slurm_allocation_is_preferred(self):
        # os.cpu_count() counts every core of the node, which is far more than a job is given: the nodes of this
        # cluster hold 192 to 288 cores, and forking one process per core inside a 16 CPU allocation is what had the
        # evaluation killed for using more memory than it asked for
        with mock.patch.dict(os.environ, {'SLURM_CPUS_PER_TASK': '16'}):
            self.assertEqual(markers.default_process_num(), 16)

    def test_a_missing_or_unusable_allocation_falls_back(self):
        for value in ('', 'all', '0', '-4'):
            with mock.patch.dict(os.environ, {'SLURM_CPUS_PER_TASK': value}):
                fallback = markers.default_process_num()
            self.assertGreaterEqual(fallback, 1, f"SLURM_CPUS_PER_TASK={value!r} must still give a usable count.")

    def test_it_never_exceeds_the_cores_of_the_machine(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertLessEqual(markers.default_process_num(), os.cpu_count())


class TestCheckSharedDir(unittest.TestCase):
    """
    The interlock that keeps a shared directory from being read for the wrong run
    """

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.shared_dir = self.folder.name
        self.names = ['contig_1', 'contig_2', 'contig_3']
        self.lens = np.asarray([5000, 7000, 9000])
        self.inputs = {
            'bam_file': '/samples/one/1-NP.bam', 'edge_len': 75,
            'contig_file': '/samples/one/contigs.fasta', 'min_contig_len': 3000, 'orf_finder': 'fast-naive',
        }

    def tearDown(self):
        self.folder.cleanup()

    def check(self, **changes):
        inputs = {**self.inputs, **{k: v for k, v in changes.items() if k in self.inputs}}
        check_shared_dir(
            shared_dir=self.shared_dir,
            contig_names=changes.get('contig_names', self.names),
            contig_lens=changes.get('contig_lens', self.lens),
            inputs=inputs,
        )

    def test_the_first_run_writes_a_manifest(self):
        self.check()
        path = os.path.join(self.shared_dir, 'manifest.json')
        self.assertTrue(os.path.exists(path))
        with open(path) as f:
            manifest = json.load(f)
        self.assertEqual(manifest['contig_num'], 3)
        self.assertEqual(manifest['total_bases'], 21000)
        self.assertEqual(manifest['min_contig_len'], 3000)
        self.assertIn('contig_names_sha256', manifest)

    def test_the_same_run_is_accepted(self):
        self.check()
        self.check()  # a second epoch of the same sample reads the artefacts back

    def test_a_different_sample_is_refused(self):
        self.check()
        for field, value in (
            ('bam_file', '/samples/two/1-NP.bam'),
            ('contig_file', '/samples/two/contigs.fasta'),
            ('min_contig_len', 5000),
            ('edge_len', 100),
            ('orf_finder', 'prodigal'),
        ):
            with self.subTest(field=field):
                with self.assertRaises(ValueError) as caught:
                    self.check(**{field: value})
                self.assertIn(field, str(caught.exception), "The error must name what differs.")

    def test_different_contigs_of_the_same_count_and_length_are_refused(self):
        # The names are hashed as well, so a cache is not reused for a different set of contigs that happens to match
        # on the count and the total length
        self.check()
        with self.assertRaises(ValueError) as caught:
            self.check(contig_names=['contig_1', 'contig_2', 'other_3'])
        self.assertIn('contig_names_sha256', str(caught.exception))

    def test_more_contigs_are_refused(self):
        self.check()
        with self.assertRaises(ValueError):
            self.check(contig_names=self.names + ['contig_4'], contig_lens=np.asarray([5000, 7000, 9000, 4000]))


class TestMarkerReuse(unittest.TestCase):
    """
    Reusing the genes and the hmmsearch hits of an earlier run over the same contigs
    """

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.output_dir = self.folder.name

    def tearDown(self):
        self.folder.cleanup()

    def test_reuse_parses_the_files_instead_of_finding_the_genes_again(self):
        for name in ('genes.faa', 'markers.domtblout'):
            with open(os.path.join(self.output_dir, name), 'w') as f:
                f.write('')

        # Neither the ORF finder nor hmmsearch may be run: they are the hour and a half this is here to save
        with mock.patch.object(markers, 'run_naive_orf_finder', side_effect=AssertionError('the ORF finder ran')), \
             mock.patch.object(markers, 'run_hmmsearch', side_effect=AssertionError('hmmsearch ran')), \
             mock.patch.object(markers, 'parse_hmmsearch', return_value={'contig_1': {'TIGR00001'}}) as parse:
            found = markers.get_contig_markers(
                contigs={'contig_1': 'ACGT'}, output_dir=self.output_dir, num_process=1, reuse=True,
            )

        self.assertEqual(found, {'contig_1': {'TIGR00001'}})
        parse.assert_called_once()

    def test_reuse_still_finds_the_genes_when_the_files_are_not_there(self):
        with mock.patch.object(markers, 'run_naive_orf_finder') as orf, \
             mock.patch.object(markers, 'run_hmmsearch') as hmm, \
             mock.patch.object(markers, 'parse_hmmsearch', return_value={}):
            markers.get_contig_markers(
                contigs={'contig_1': 'ACGT'}, output_dir=self.output_dir, num_process=1, reuse=True,
            )

        orf.assert_called_once()
        hmm.assert_called_once()

    def test_without_reuse_the_genes_are_found_again(self):
        for name in ('genes.faa', 'markers.domtblout'):
            with open(os.path.join(self.output_dir, name), 'w') as f:
                f.write('')

        with mock.patch.object(markers, 'run_naive_orf_finder') as orf, \
             mock.patch.object(markers, 'run_hmmsearch') as hmm, \
             mock.patch.object(markers, 'parse_hmmsearch', return_value={}):
            markers.get_contig_markers(
                contigs={'contig_1': 'ACGT'}, output_dir=self.output_dir, num_process=1, reuse=False,
            )

        # The files are there, but without 'reuse' they must be written anew
        orf.assert_called_once()
        hmm.assert_called_once()


if __name__ == '__main__':
    unittest.main()
