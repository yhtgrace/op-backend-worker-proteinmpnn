from modelcore.results import Result


class SequenceResult(Result):
    def build_key(self):
        model_name = self.model_id
        sequence = self.sequence
        output_type = self.output_type
        prefix = self.prefix

        seq_hash = self.get_sequence_hash(sequence)
        key = f"sequences/{model_name}/"
        if self.prefix:
            key += f"{prefix}/"
        key += f"{seq_hash[:6]}/{seq_hash[6:]}/{output_type}"
        return key

    def encode(self) -> bytes:
        return str(str(self.sequence) + "," + str(self.output)).encode("utf-8")

    def decode(self, data: bytes) -> str:
        return data.decode("utf-8")


class GenerateResult(SequenceResult):
    def build_key(self):
        model_name = self.model_id
        prefix = self.prefix
        assert prefix, "prefix is not set!"
        key = f"sequences/{model_name}/{prefix}/generate"
        return key
