from resource import StringResource

class ReversePromptTemplate:
    def format(self, resource: StringResource) -> str:
        return f"Reverse this string: '{resource.input_text}'"
