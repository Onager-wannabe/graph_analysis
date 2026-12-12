
class UnionFind:
    """Disjoint Set Union with path compression and union by rank."""

    def __init__(self, elements=()):
        self.parent = {}
        self.rank = {}
        self.component_count = 0

        for element in elements:
            self.add(element)

    def add(self, element):
        """Add an element as a new independent set."""

        if element not in self.parent:
            self.parent[element] = element
            self.rank[element] = 0
            self.component_count += 1

    def find(self, element):
        """Return the representative of the element's set."""

        if element not in self.parent:
            raise KeyError(f"Unknown element: {element}")

        # Find the root.
        root = element

        while self.parent[root] != root:
            root = self.parent[root]

        # Path compression.
        current = element

        while self.parent[current] != current:
            parent = self.parent[current]
            self.parent[current] = root
            current = parent

        return root

    def union(self, first, second):
        """
        Merge the sets containing first and second.

        Returns:
            True if two different sets were merged.
            False if they already belonged to the same set.
        """

        root_first = self.find(first)
        root_second = self.find(second)

        if root_first == root_second:
            return False

        # Union by rank.
        if self.rank[root_first] < self.rank[root_second]:
            root_first, root_second = root_second, root_first

        self.parent[root_second] = root_first

        if self.rank[root_first] == self.rank[root_second]:
            self.rank[root_first] += 1

        self.component_count -= 1

        return True

    def connected(self, first, second):
        """Return True if both elements belong to the same set."""

        return self.find(first) == self.find(second)

    def __len__(self):
        """Return the number of elements."""

        return len(self.parent)
