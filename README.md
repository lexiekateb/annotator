# Manual Labling Helper

## Usage
1. clone the repository
2. `pip install streamlit pandas pyyaml`
3. `streamlit run app.py`

Streamlit should open a localhost browser tab that will run the app.
Can also be deployed natively, but I find the localhost the easiest.


To do manual labeling:
1. (optional) upload YAML file
2. configure settings in sidebar
3. upload CSV (or provide path, if running local)
4. label!
5. when finished, you can download a new CSV with the default column header of "label" for your annotations

### CSV format
A CSV must have some sort of link to the content you want to annotate. If annotating TikToks, a simple column of just TikTok ids works best. TikTok requires specific embedding in an iFrame that breaks with a simple link to the TikTok.

You do not need to have a predetermined column for your labels. Whatever you set your label column to be in the side menu, that is the column name for your labels when you download the CSV. 

### YAML format
You can use a YAML file to automatically fill settings from a previous project.
The repository contains an example YAML file with appropriate formatting.

### Sidebar Options
Can be set automatically with a YAML file.

It is important to update the Project Name to match what project you are working on! This is how the app remembers the place you last left off. Otherwise, it will default to the first empty 'label' row.

- *link column*: column header for content link in CSV
- *ID column'*: only useful for TikToks
- *label column*: will determine where app inserts/looks for labels. If it does not exist, will create a column for labels
- *Labels*: comma separated list of all the options you want to use for labels. Will show on the right side of the screen
- *upload CSV*: upload the CSV of your data here
- *prefer external viewing*: will not attempt to embed the content, but instead create a new tab that follows the link
- *Load/Reload CSV*: updates the app with the CSV you are using; must click this to begin labeling.
- *Reset Checkpoint*: if a checkpoint is found, the app will automatically set itself to that index to begin labeling. Resetting the index sets it to 0, the beginning of the CSV
- *video_description*: not shown; if you include a column called video_description, it will show on the right

## Notes
- Given a project name, app will create a JSON file that will note the current index in the CSV. If you exit and return, as long as you set the correct project name, you can start off from the same index
- Will automatically skip rows that already have a label; will not overwrite this data unless you use buttons to go forward/back or update the checkpoint in JSON file
- the height is set for tiktok videos right now; if you want to change the height/width, update the `render_video` function in app.py