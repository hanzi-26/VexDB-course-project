"""Dependency-free inference for a small query/budget policy exported as JSON."""


def choose_action(features,profile):
    node=profile['tree']
    while 'feature' in node:
        node=node['left'] if features[node['feature']]<=node['threshold'] else node['right']
    values=node['values'];best=max(range(len(values)),key=lambda i:values[i])
    if values[best]<=profile['margin']:best=profile['fallback']
    return profile['actions'][best]
