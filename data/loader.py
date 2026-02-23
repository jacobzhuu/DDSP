import os


class FileIO(object):
    @staticmethod
    def _parse_item(token):
        token = token.strip()
        if token == "":
            return None
        try:
            return int(token)
        except ValueError:
            return token

    @staticmethod
    def load_data_set(file_path, model_type="sequential"):
        if not os.path.exists(file_path):
            raise FileNotFoundError("Data file not found: {}".format(file_path))
        data = {}
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if line == "" or line.startswith("#"):
                    continue
                if ":" in line:
                    user, raw_items = line.split(":", 1)
                    tokens = raw_items.strip().split()
                else:
                    tokens = line.split()
                    if len(tokens) < 2:
                        continue
                    user, tokens = tokens[0], tokens[1:]
                items = []
                for token in tokens:
                    parsed = FileIO._parse_item(token)
                    if parsed is not None:
                        items.append(parsed)
                data[str(user).strip()] = items
        return data

    @staticmethod
    def load_social_data(file_path):
        if not os.path.exists(file_path):
            raise FileNotFoundError("Social file not found: {}".format(file_path))
        social = {}
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if line == "" or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue
                u, v = parts[0], parts[1]
                w = 1.0
                if len(parts) > 2:
                    try:
                        w = float(parts[2])
                    except ValueError:
                        w = 1.0
                if u not in social:
                    social[u] = {}
                social[u][v] = w
        return social

    @staticmethod
    def write_file(out_dir, file_name, content):
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, file_name)
        with open(path, "w", encoding="utf-8") as f:
            if isinstance(content, str):
                f.write(content)
                return
            for line in content:
                text = str(line)
                if not text.endswith("\n"):
                    text += "\n"
                f.write(text)
