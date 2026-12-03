import random
import unittest

from tools.check_paired_wave64 import M32, PROGRAMS, START, inputs, model, selected


def mask(active, test):
    return sum(1 << lane for lane in range(64) if active[lane] and test(lane))


class MaskSourceReferenceTests(unittest.TestCase):
    def waves(self, name):
        data = inputs(random.Random(11))[:64 * 32]
        for at in range(0, len(data), 64):
            words = data[at:at + 64]
            values = [word & 0x7fffffff for word in words]
            yield values, [word >> 31 for word in words], model(START + PROGRAMS[name], words, 0)

    def test_a_compare_takes_its_threshold_before_its_mask_replaces_it(self):
        for values, active, got in self.waves('mask_source'):
            first = mask(active, lambda lane: values[lane] > 1000)
            second = mask(active, lambda lane: values[lane] > 1500)
            self.assertEqual(got[0][2], first.bit_count())
            low = first & 0x7ff
            third = mask(active, lambda lane: values[lane] > low) & M32
            carry = mask(active, lambda lane: third + values[lane] > M32)
            for lane, row in enumerate(got):
                self.assertEqual(row[3], carry.bit_count())
                if active[lane]:
                    self.assertEqual(row[0], values[lane] if second >> lane & 1 else 5)
                    pick = values[lane] if first >> lane & 1 else lane
                    self.assertEqual(row[1], (third + values[lane] + pick) & M32)

    def test_a_carry_replaces_its_addend(self):
        for values, active, got in self.waves('carry_source'):
            carry = mask(active, lambda lane: values[lane] >= 1024)
            for lane, row in enumerate(got):
                self.assertEqual(row[2:], [carry.bit_count(), 0])
                if active[lane]:
                    self.assertEqual(row[:2], [(values[lane] - 1024) & M32, lane + 7 + (carry >> lane & 1)])

    def test_vcc_is_a_number_until_a_compare_replaces_it(self):
        for values, active, got in self.waves('vcc_source'):
            low = mask(active, lambda lane: values[lane] > 1000)
            high = mask(active, lambda lane: values[lane] > 1500)
            for lane, row in enumerate(got):
                self.assertEqual(row[2:], [low.bit_count(), high.bit_count()])
                if active[lane]:
                    self.assertEqual(row[0], (values[lane] + 1000) & M32 if high >> lane & 1 else 5)
                    self.assertEqual(row[1], values[lane] if low >> lane & 1 else 1500)

    def test_some_wave_tells_the_number_from_zero(self):
        # What a translation that reads zero instead would leave in s20.
        for name in ('mask_source', 'vcc_source'):
            self.assertTrue(any(row[0][2] != sum(on and value > 0 for value, on in zip(values, active))
                                for values, active, row in self.waves(name)), name)

    def test_each_program_runs_in_whole_and_part_waves(self):
        cases = {(name, threads) for name, _, threads in selected()}
        for name in ('mask_source', 'carry_source', 'vcc_source'):
            self.assertTrue({(name, 64), (f'{name}_half', 32), (f'{name}_part36', 36), (f'{name}_part48', 48)} <= cases)


if __name__ == '__main__':
    unittest.main()
